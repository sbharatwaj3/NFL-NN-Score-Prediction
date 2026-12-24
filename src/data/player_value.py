"""How well each player performed, game by game, on one scale for all positions.

A value of 0 is an average regular at the position and 1 is one standard deviation
better. It comes from what the play-by-play credits to the player:

* QB: EPA per dropback.
* RB, WR, TE: scrimmage yards, with 10 extra per touchdown.
* DL, LB, DB: sacks, hits, tackles for loss, interceptions, passes defended and
  forced fumbles, plus a share of how well the whole defence did.
* OL: nobody is credited on a play, so a lineman gets his line's sack rate and
  rushing EPA while he is on the field.

The centre and spread of every scale come from the training seasons only.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data.constants import GAME_ID, SEASON, TEAM, TEAM_MAP, WEEK
from src.data.scale_features import TRAIN_SEASONS
from src.sim.models import POSITION_GROUPS

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
VALUE_GROUPS = ("QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB")
REGULAR_SHARE = 0.3  # snaps that make a player a regular, for the scale
UNIT_CREDIT = 0.4  # how much of a defender's value is the whole defence's
QB_GAME = 35  # dropbacks that count as one full game
# Points a defender's play is worth on the splash scale.
SPLASH = {"sack": 2.0, "qb_hit": 1.0, "tackle_for_loss": 1.0, "interception": 4.0,
          "pass_defense": 1.5, "forced_fumble_player": 2.5}
SPLASH_COLUMNS = {
    "sack_player_id": "sack", "qb_hit_1_player_id": "qb_hit",
    "qb_hit_2_player_id": "qb_hit", "tackle_for_loss_1_player_id": "tackle_for_loss",
    "tackle_for_loss_2_player_id": "tackle_for_loss",
    "interception_player_id": "interception",
    "pass_defense_1_player_id": "pass_defense",
    "pass_defense_2_player_id": "pass_defense",
    "forced_fumble_player_1_player_id": "forced_fumble_player",
    "half_sack_1_player_id": "half_sack", "half_sack_2_player_id": "half_sack"}
PLAY_COLUMNS = [GAME_ID, SEASON, WEEK, "posteam", "defteam", "epa", "pass", "rush",
                "sack", "qb_epa", "passer_id", "receiver_player_id",
                "rusher_player_id", "receiving_yards", "rushing_yards",
                "pass_touchdown", "rush_touchdown", *SPLASH_COLUMNS]
KEYS = ["gsis_id", SEASON, WEEK]


def load_plays() -> pd.DataFrame:
    return pd.concat([pd.read_parquet(RAW / f"{name}.parquet", columns=PLAY_COLUMNS)
                      for name in ("pbp_warmup", "pbp")], ignore_index=True)


def load_snaps() -> pd.DataFrame:
    """Snap shares with ``gsis_id`` and value group, from 2014 on."""
    snaps = pd.concat([pd.read_parquet(RAW / "snap_counts_rookie_warmup.parquet"),
                       pd.read_parquet(RAW / "snap_counts.parquet")], ignore_index=True)
    rosters = pd.read_parquet(RAW / "rosters_weekly.parquet",
                              columns=["gsis_id", "pfr_id", "position"])
    # An ID mapping, not a statistic, so any season's row may supply it.
    ids = rosters.dropna(subset=["gsis_id", "pfr_id"]).drop_duplicates("pfr_id")
    ids = ids.set_index("pfr_id")
    snaps["gsis_id"] = snaps["pfr_player_id"].map(ids["gsis_id"])
    position = snaps["pfr_player_id"].map(ids["position"]).fillna(snaps["position"])
    snaps["group"] = position.map(lambda p: POSITION_GROUPS.get(p, p))
    snaps[TEAM] = snaps[TEAM].replace(TEAM_MAP)
    snaps["share"] = snaps[["offense_pct", "defense_pct"]].max(axis=1)
    snaps = snaps[snaps["gsis_id"].notna() & snaps["group"].isin(VALUE_GROUPS)
                  & (snaps[SEASON] >= 2014)]
    return snaps.drop_duplicates(KEYS)[[*KEYS, TEAM, "group", "share"]]


def _unit_games(plays) -> pd.DataFrame:
    """Per team and game: how the line and the defence did, higher is better."""
    offense = plays.groupby([SEASON, WEEK, "posteam"])
    rushes = plays[plays["rush"] == 1].groupby([SEASON, WEEK, "posteam"])["epa"].mean()
    line = pd.DataFrame({"sack_rate": offense["sack"].sum() / offense["pass"].sum(),
                         "rush_epa": rushes})
    defense = -plays.groupby([SEASON, WEEK, "defteam"])["epa"].mean()
    line.index.names = defense.index.names = [SEASON, WEEK, TEAM]
    out = line.join(defense.rename("defense")).reset_index()
    out[TEAM] = out[TEAM].replace(TEAM_MAP)
    train = out[out[SEASON].isin(TRAIN_SEASONS)]

    def z(name):
        return (out[name] - train[name].mean()) / train[name].std()

    out["line"] = (z("rush_epa") - z("sack_rate")) / np.sqrt(2)
    out["unit"] = z("defense")
    return out[[SEASON, WEEK, TEAM, "line", "unit"]].fillna(0.0)


def game_values(plays, snaps) -> pd.DataFrame:
    """One row per player per game played: ``value`` and its ``weight``.

    The weight is 1 for a game, or a quarterback's dropbacks over ``QB_GAME``.
    """
    plays = plays[((plays["pass"] == 1) | (plays["rush"] == 1)) & plays["epa"].notna()]

    def credited(column, value):
        rows = plays[plays[column].notna()]
        return pd.DataFrame({"gsis_id": rows[column], SEASON: rows[SEASON],
                             WEEK: rows[WEEK], "x": value(rows)})

    passing = credited("passer_id", lambda r: r["qb_epa"]).groupby(KEYS)["x"].agg(
        epa="sum", dropbacks="size")
    scrimmage = pd.concat([
        credited("receiver_player_id", lambda r: r["receiving_yards"].fillna(0)
                 + 10 * r["pass_touchdown"]),
        credited("rusher_player_id", lambda r: r["rushing_yards"].fillna(0)
                 + 10 * r["rush_touchdown"])]).groupby(KEYS)["x"].sum()
    points = {**SPLASH, "half_sack": SPLASH["sack"] / 2}
    splash = pd.concat([
        credited(column, lambda r, p=points[kind]: p)
        for column, kind in SPLASH_COLUMNS.items()]).groupby(KEYS)["x"].sum()

    games = snaps.merge(_unit_games(plays), on=[SEASON, WEEK, TEAM], how="left")
    games = games.join(passing, on=KEYS).join(
        scrimmage.rename("scrimmage"), on=KEYS).join(splash.rename("splash"), on=KEYS)
    games = games.fillna({"epa": 0, "dropbacks": 0, "scrimmage": 0, "splash": 0,
                          "line": 0, "unit": 0})
    group = games["group"]
    games["weight"] = np.where(group == "QB", games["dropbacks"] / QB_GAME, 1.0)
    raw = np.select(
        [group == "QB", group.isin(["RB", "WR", "TE"]), group == "OL"],
        [games["epa"] / games["dropbacks"].clip(lower=1), games["scrimmage"],
         games["line"]], games["splash"])
    games["raw"] = raw
    regular = games[games[SEASON].isin(TRAIN_SEASONS)
                    & (games["share"] >= REGULAR_SHARE) & (games["weight"] > 0.2)]
    # Spread between players over a season, not between single games.
    means = regular.groupby(["group", "gsis_id", SEASON])["raw"].agg(["mean", "size"])
    means = means[means["size"] >= 6]["mean"].groupby("group").agg(["mean", "std"])
    centre, spread = group.map(means["mean"]), group.map(means["std"])
    value = (games["raw"] - centre) / spread
    defender = group.isin(["DL", "LB", "DB"])
    games["value"] = np.where(
        defender, (1 - UNIT_CREDIT) * value + UNIT_CREDIT * games["unit"], value)
    return games[games["weight"] > 0][[*KEYS, TEAM, "group", "share", "value", "weight"]]


def season_values(games) -> pd.DataFrame:
    """Per player and season: value, games, mean share and main team."""
    weighted = games.assign(total=games["value"] * games["weight"])
    out = weighted.groupby(["gsis_id", SEASON]).agg(
        total=("total", "sum"), weight=("weight", "sum"), games=(WEEK, "size"),
        share=("share", "mean"), group=("group", "last"), team=(TEAM, "last"),
        first_team=(TEAM, "first"))
    out["value"] = out["total"] / out["weight"]
    return out.drop(columns="total").reset_index()

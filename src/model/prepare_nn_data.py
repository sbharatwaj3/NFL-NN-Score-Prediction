"""Turn the master game table into scaled sequences for the GRU.

For every game, each team gets its last ``seq_len`` games, oldest first and
padded on the left with zeros, plus a context vector for the matchup. Splits are
chronological and every scaler is fit on the training seasons only.

Usage (from the repo root, after extract_targets.py):
    python src/model/prepare_nn_data.py [--seq-len 8]
"""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.data.build_features import ROSTER_FEATURES
from src.data.clean_and_engineer import EWMA_SPANS, FEATURE_NAMES
from src.data.constants import GAME_ID, SEASON, TEAM, WEEK
from src.data.scale_features import TRAIN_SEASONS
from src.model.extract_targets import (
    BOX_STATS, BOX_TARGETS, OUTPUT as MASTER, POST_STATS, SCORE_TARGETS)

PROCESSED = MASTER.parent
SPLITS = PROCESSED / "nn_splits.pt"
SCALERS = PROCESSED / "nn_scalers.joblib"
SCHEMA = PROCESSED / "nn_schema.json"

SEQ_LEN = 8
SPLIT_SEASONS = {"train": list(TRAIN_SEASONS), "val": [2023], "test": [2024, 2025]}
META = [GAME_ID, SEASON, WEEK, "home_team", "away_team"]

# What happened in a past game, for the team and for its opponent.
ACTUAL = ["score", *BOX_STATS, *POST_STATS]
# What was known about the team going into that past game.
PREGAME = [f"{name}{suffix}"
           for suffix in ("", *(f"_ewm{span}" for span in EWMA_SPANS))
           for name in FEATURE_NAMES.values()]
TEAM_FEATURES = [
    "points_scored", *ACTUAL[1:],
    "points_allowed", *(f"opp_{stat}" for stat in ACTUAL[1:]),
    "is_home", "rest", "games_played",
    *(f"pre_{stat}" for stat in PREGAME + ROSTER_FEATURES),
]

# Home minus away, both as they stood before kickoff.
DIFFERENTIALS = [f"{name}{suffix}" for suffix in ("", "_ewm5")
                 for name in FEATURE_NAMES.values()]
MATCHUP = [
    "temp", "wind", "is_dome", "is_playoff", "weather_imputed",
    "h2h_shrunk_rate", "h2h_sig_flag",
    "home_gm_aggressiveness_tier", "away_gm_aggressiveness_tier",
    "home_owner_meddling_tier", "away_owner_meddling_tier",
]

# A team's rolling stats restart every season, so early on they rest on one or
# two games. The matchup features use them shrunk toward the preseason figure.
STEADY_PRIOR_GAMES = 6
STEADY = ["ppg", "papg", "pass_epa", "rush_epa", "def_pass_epa_allowed",
          "def_rush_epa_allowed", "plays_per_game", "pass_rate", "yards_per_play"]
SHORT_WEEK_DAYS = 5  # a Sunday to Thursday turnaround is 4
REST_RANGE = (4, 14)
VALUES = ["qb_value", "skill_value", "line_value", "front_value", "secondary_value"]
CHANGE_GAMES = 8
# Today's lineup against the ones behind the team's recent results: a trade, a new
# quarterback or an injury shows here before it can show in any rolling stat.
CHANGES = [f"{name}_change" for name in VALUES]
MATCHUP_DERIVED = [
    *(f"{side}_{stat}" for side in ("home", "away")
      for stat in ROSTER_FEATURES + CHANGES),
    *(f"{side}_{stat}" for side in ("home", "away")
      for stat in ("rest_days", "short_week", "points_matchup", "pass_matchup",
                   "rush_matchup", "yards_per_play_steady")),
    "combined_pace", "combined_pass_rate", "wind_x_pass_rate",
    "dome_x_pass_rate",
]
FLAGS = ["is_dome", "is_playoff", "weather_imputed", "h2h_sig_flag",
         "home_qb_out", "away_qb_out", "home_short_week", "away_short_week"]
CONTEXT_FEATURES = (MATCHUP + [f"diff_{stat}" for stat in DIFFERENTIALS]
                    + MATCHUP_DERIVED)


def steady(value, preseason, games_played):
    """A season-to-date mean shrunk toward the figure the team started from."""
    return (games_played * value + STEADY_PRIOR_GAMES * preseason) / (
        games_played + STEADY_PRIOR_GAMES)


def matchup_features(home, away, wind, is_dome) -> dict:
    """``MATCHUP_DERIVED`` by name, from numbers or from whole columns.

    ``home`` and ``away`` map each ``ROSTER_FEATURES`` and ``CHANGES`` name, each
    ``STEADY`` name (already shrunk) and ``rest`` to its value. The simulator calls
    this too.

    A defence's figures are what it ALLOWS, so an attack meets a soft defence
    when both numbers are high. They are therefore added, not subtracted.
    """
    out = {}
    for side, own, other in (("home", home, away), ("away", away, home)):
        for stat in ROSTER_FEATURES + CHANGES:
            out[f"{side}_{stat}"] = own[stat]
        out[f"{side}_rest_days"] = np.clip(own["rest"], *REST_RANGE)
        out[f"{side}_short_week"] = (own["rest"] <= SHORT_WEEK_DAYS) * 1.0
        out[f"{side}_points_matchup"] = (own["ppg"] + other["papg"]) / 2
        out[f"{side}_pass_matchup"] = own["pass_epa"] + other["def_pass_epa_allowed"]
        out[f"{side}_rush_matchup"] = own["rush_epa"] + other["def_rush_epa_allowed"]
        out[f"{side}_yards_per_play_steady"] = own["yards_per_play"]
    out["combined_pace"] = home["plays_per_game"] + away["plays_per_game"]
    out["combined_pass_rate"] = (home["pass_rate"] + away["pass_rate"]) / 2
    out["wind_x_pass_rate"] = wind * out["combined_pass_rate"]
    out["dome_x_pass_rate"] = is_dome * out["combined_pass_rate"]
    return out


def build_team_log(master: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, in the order each team played them."""
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        columns = [
            *(master[f"{side}_{stat}"] for stat in ACTUAL),
            *(master[f"{other}_{stat}"] for stat in ACTUAL),
            pd.Series(float(side == "home"), index=master.index),
            master[f"{side}_rest"], master[f"{side}_games_played"],
            *(master[f"{side}_{stat}"] for stat in PREGAME + ROSTER_FEATURES),
        ]
        rows = pd.concat(columns, axis=1, keys=TEAM_FEATURES).astype(float)
        for key in (GAME_ID, SEASON, WEEK):
            rows[key] = master[key]
        rows[TEAM] = master[f"{side}_team"]
        sides.append(rows)
    log = pd.concat(sides, ignore_index=True)
    # Two games in one week would let a same-week result into a sequence.
    if log.duplicated([TEAM, SEASON, WEEK]).any():
        raise ValueError("a team has two games in the same week")
    return log.sort_values([TEAM, SEASON, WEEK]).reset_index(drop=True)


def build_histories(log: pd.DataFrame, seq_len: int):
    """For each log row, that team's previous ``seq_len`` games.

    Returns (values, game ids). A blank game id marks a padded step.
    """
    values = log[TEAM_FEATURES].to_numpy()
    game_ids = log[GAME_ID].to_numpy(dtype=object)
    histories = np.zeros((len(log), seq_len, len(TEAM_FEATURES)))
    sources = np.full((len(log), seq_len), "", dtype=object)
    for rows in log.groupby(TEAM).indices.values():  # already in playing order
        for n, row in enumerate(rows):
            past = rows[max(0, n - seq_len):n]
            if len(past):
                histories[row, -len(past):] = values[past]
                sources[row, -len(past):] = game_ids[past]
    return histories, sources


def steady_stats(log: pd.DataFrame) -> pd.DataFrame:
    """``STEADY`` for each row of the team log, from earlier games only.

    A team's first row of a season holds its preseason figures.
    """
    columns = [f"pre_{stat}" for stat in STEADY]
    preseason = log.groupby([TEAM, SEASON])[columns].transform("first")
    out = steady(log[columns], preseason, log[["games_played"]].to_numpy())
    return out.set_axis(STEADY, axis=1)


def value_changes(log: pd.DataFrame) -> pd.DataFrame:
    """``CHANGES`` for each row of the team log; 0 before a team's first game."""
    columns = [f"pre_{name}" for name in VALUES]
    recent = log.groupby(TEAM)[columns].transform(
        lambda s: s.shift(1).rolling(CHANGE_GAMES, min_periods=1).mean())
    return (log[columns] - recent).fillna(0.0).set_axis(CHANGES, axis=1)


def build_context(master: pd.DataFrame, log: pd.DataFrame, rows: dict) -> np.ndarray:
    """``rows`` maps "home" and "away" to each game's row in ``log``."""
    differentials = pd.DataFrame({
        f"diff_{stat}": master[f"home_{stat}"] - master[f"away_{stat}"]
        for stat in DIFFERENTIALS})
    steady_log = steady_stats(log).join(value_changes(log))
    sides = []
    for side in ("home", "away"):
        values = steady_log.iloc[rows[side]].reset_index(drop=True)
        for stat in ROSTER_FEATURES + ["rest"]:
            values[stat] = master[f"{side}_{stat}"].astype(float)
        sides.append(values)
    derived = pd.DataFrame(matchup_features(*sides, master["wind"], master["is_dome"]))
    return pd.concat([master[MATCHUP], differentials, derived],
                     axis=1)[CONTEXT_FEATURES].to_numpy(float)


def _scale_steps(scaler, steps, real):
    """Scale the real steps; padded ones stay exactly zero."""
    scaled = np.zeros_like(steps)
    scaled[real] = scaler.transform(steps[real])
    return scaled


def build_splits(master: pd.DataFrame, seq_len: int = SEQ_LEN):
    """Return (splits, scalers, schema); nothing is written to disk."""
    if seq_len < 1:
        raise ValueError("seq_len must be at least 1")
    master = master.sort_values([SEASON, WEEK, "gameday", GAME_ID]).reset_index(
        drop=True)
    log = build_team_log(master)
    histories, sources = build_histories(log, seq_len)
    row_of = pd.Series(log.index, index=pd.MultiIndex.from_frame(log[[GAME_ID, TEAM]]))
    rows = {side: row_of.loc[pd.MultiIndex.from_frame(
        master[[GAME_ID, f"{side}_team"]])].to_numpy() for side in ("home", "away")}

    train = master[SEASON].isin(SPLIT_SEASONS["train"]).to_numpy()
    train_rows = np.concatenate([rows["home"][train], rows["away"][train]])
    context = build_context(master, log, rows)
    y_score = master[SCORE_TARGETS].to_numpy(float)
    y_box = master[BOX_TARGETS].to_numpy(float)
    scalers = {
        "team_seq_scaler": StandardScaler().fit(
            histories[train_rows][sources[train_rows] != ""]),
        "context_scaler": StandardScaler().fit(context[train]),
        "score_scaler": StandardScaler().fit(y_score[train]),
        "box_scaler": StandardScaler().fit(y_box[train]),
    }
    # Flags stay 0/1: some are so rare that scaling would turn a 1 into 20 or more.
    flags = [CONTEXT_FEATURES.index(c) for c in FLAGS]
    scalers["context_scaler"].mean_[flags] = 0.0
    scalers["context_scaler"].scale_[flags] = 1.0

    arrays = {
        "context": scalers["context_scaler"].transform(context),
        "y_score": scalers["score_scaler"].transform(y_score),
        "y_box": scalers["box_scaler"].transform(y_box),
        "y_score_raw": y_score,
        "y_box_raw": y_box,
    }
    histories = _scale_steps(scalers["team_seq_scaler"], histories, sources != "")
    for side in ("home", "away"):
        arrays[f"{side}_seq"] = histories[rows[side]]

    splits = {}
    for name, seasons in SPLIT_SEASONS.items():
        mask = master[SEASON].isin(seasons).to_numpy()
        splits[name] = {
            key: torch.tensor(array[mask], dtype=torch.float32)
            for key, array in arrays.items()}
        splits[name]["meta"] = {c: master.loc[mask, c].tolist() for c in META}
        for side in ("home", "away"):  # which game each step came from
            splits[name][f"{side}_seq_games"] = sources[rows[side][mask]].tolist()

    schema = {
        "seq_len": seq_len,
        "team_feature_dim": len(TEAM_FEATURES),
        "context_dim": len(CONTEXT_FEATURES),
        "split_counts": {name: len(s["context"]) for name, s in splits.items()},
        "split_seasons": SPLIT_SEASONS,
        "team_features": TEAM_FEATURES,
        "context_features": CONTEXT_FEATURES,
        "score_targets": SCORE_TARGETS,
        "box_targets": BOX_TARGETS,
        "padding": "left; padded steps are all zeros after scaling",
    }
    return splits, scalers, schema


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    seq_len = parser.parse_args().seq_len

    splits, scalers, schema = build_splits(pd.read_parquet(MASTER), seq_len)
    torch.save(splits, SPLITS)
    joblib.dump(scalers, SCALERS)
    SCHEMA.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(f"games: {schema['split_counts']}")
    print(f"seq_len={seq_len} team_feature_dim={schema['team_feature_dim']} "
          f"context_dim={schema['context_dim']}")
    print(f"-> {SPLITS}\n-> {SCALERS}\n-> {SCHEMA}")


if __name__ == "__main__":
    main()

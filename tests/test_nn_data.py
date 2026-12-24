"""Verification suite for the Phase 3 sequence data pipeline.

Checks the real output in data/processed/, so run extract_targets.py and
prepare_nn_data.py first.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.constants import TEAM_MAP
from src.model import dataset as ds
from src.model import prepare_nn_data as prep
from src.model.extract_targets import (
    BOX_TARGETS, OUTPUT as MASTER, RAW_DIR, SCORE_TARGETS, box_score_totals)

SPLIT_NAMES = ("train", "val", "test")
BATCH_KEYS = {"home_seq", "away_seq", "context", "y_score", "y_box",
              "y_score_raw", "y_box_raw", "game_id"}


@pytest.fixture(scope="module")
def master():
    return pd.read_parquet(MASTER)


@pytest.fixture(scope="module")
def splits():
    return torch.load(prep.SPLITS, weights_only=True)


@pytest.fixture(scope="module")
def loaders():
    return ds.get_dataloaders()


@pytest.fixture(scope="module")
def schedules():
    """Raw results, independent of anything the pipeline derived from them."""
    games = pd.read_parquet(RAW_DIR / "schedules.parquet")
    for column in ("home_team", "away_team"):
        games[column] = games[column].replace(TEAM_MAP)
    return games.dropna(subset=["home_score"])


# ------------------------------------------------------------------ targets

def test_box_score_totals_adds_laterals_and_maps_team_codes():
    pbp = pd.DataFrame({
        "game_id": ["g"] * 4,
        "posteam": ["OAK", "OAK", "KC", None],
        "passing_yards": [30.0, None, -4.0, None],
        "rushing_yards": [None, 5.0, None, None],
        "lateral_rushing_yards": [None, 7.0, None, None],
        "pass_touchdown": [1.0, 0.0, 0.0, 0.0],
        "rush_touchdown": [0.0, 1.0, 0.0, 0.0],
    })
    totals = box_score_totals(pbp).set_index("team")
    assert totals.loc["LV"].drop("game_id").tolist() == [30, 12, 1, 1]
    # KC threw for -4 and never ran: yardage is floored at zero.
    assert totals.loc["KC"].drop("game_id").tolist() == [0, 0, 0, 0]


def test_known_box_score(master):
    """Rams 54, Chiefs 51 in 2018: Goff 413 yards, Mahomes 478 and 5 giveaways."""
    game = master.set_index("game_id").loc["2018_11_KC_LA"]
    assert (game.home_score, game.away_score) == (54, 51)
    assert (game.home_pass_yards, game.home_pass_tds) == (413, 4)
    assert (game.away_pass_yards, game.away_pass_tds) == (478, 6)
    assert game.away_turnovers == 5


def test_box_scores_are_realistic(master, schedules):
    targets = SCORE_TARGETS + BOX_TARGETS
    assert len(targets) == 12
    assert set(master["game_id"]) == set(schedules["game_id"])
    assert master["game_id"].is_unique
    assert not master[targets].isna().any().any()
    assert (master[targets] >= 0).all().all()

    def mean(stat):
        return master[[f"home_{stat}", f"away_{stat}"]].to_numpy().mean()

    assert 180 <= mean("pass_yards") <= 270
    assert 85 <= mean("rush_yards") <= 145
    assert 0.8 <= mean("turnovers") <= 2.0


# ------------------------------------------------------------------ leakage

def test_splits_are_chronological(splits):
    seasons = {name: set(splits[name]["meta"]["season"]) for name in SPLIT_NAMES}
    assert seasons == {"train": set(range(2015, 2023)), "val": {2023},
                       "test": {2024, 2025}}


def test_sequences_hold_only_earlier_games(splits, schedules):
    """Un-scale 3 random games' sequences and match them to the raw results."""
    schema = json.loads(prep.SCHEMA.read_text(encoding="utf-8"))
    scaler = ds.load_scalers()["team_seq_scaler"]
    points = [schema["team_features"].index(c)
              for c in ("points_scored", "points_allowed")]

    pool = [(name, i) for name in ("val", "test")
            for i in range(len(splits[name]["meta"]["game_id"]))]
    picks = np.random.default_rng(7).choice(len(pool), size=3, replace=False)
    for name, i in (pool[p] for p in picks):
        split = splits[name]
        when = (split["meta"]["season"][i], split["meta"]["week"][i])
        for side in ("home", "away"):
            team = split["meta"][f"{side}_team"][i]
            played = schedules[(schedules["home_team"] == team)
                               | (schedules["away_team"] == team)]
            earlier = played[[(s, w) < when for s, w in
                              zip(played["season"], played["week"])]]
            expected = earlier.sort_values(["season", "week"]).tail(
                schema["seq_len"])

            assert split[f"{side}_seq_games"][i] == expected["game_id"].tolist()
            at_home = expected["home_team"] == team
            scored = expected["home_score"].where(at_home, expected["away_score"])
            allowed = expected["away_score"].where(at_home, expected["home_score"])
            actual = scaler.inverse_transform(split[f"{side}_seq"][i])[:, points]
            np.testing.assert_allclose(
                actual, np.column_stack([scored, allowed]), atol=1e-3)


def test_no_input_changes_when_the_future_changes(master):
    """Rewrite every result from one week on; inputs up to it must not move."""
    cutoff = (2024, 10)
    future = np.array([(s, w) >= cutoff for s, w in
                       zip(master["season"], master["week"])])
    outcome = [c for c in master.columns if c in SCORE_TARGETS + BOX_TARGETS
               or "_post_" in c]
    changed = master.copy()
    changed[outcome] = changed[outcome].astype(float)
    changed.loc[future, outcome] += 1000.0

    before, scalers, _ = prep.build_splits(master)
    after, scalers_after, _ = prep.build_splits(changed)
    for name, scaler in scalers.items():
        np.testing.assert_array_equal(scaler.mean_, scalers_after[name].mean_)
        np.testing.assert_array_equal(scaler.scale_, scalers_after[name].scale_)

    meta = before["test"]["meta"]
    upto = torch.tensor([(s, w) <= cutoff
                         for s, w in zip(meta["season"], meta["week"])])
    for key in ("home_seq", "away_seq", "context"):
        assert torch.equal(before["train"][key], after["train"][key])
        assert torch.equal(before["val"][key], after["val"][key])
        assert torch.equal(before["test"][key][upto], after["test"][key][upto])
    # The change is visible where it should be, so the check above has teeth.
    assert not torch.equal(before["test"]["home_seq"][~upto],
                           after["test"]["home_seq"][~upto])


def test_matchup_features_by_hand():
    def side(base, rest):
        return {**{stat: base for stat in prep.STEADY},
                **{stat: 0.0 for stat in prep.ROSTER_FEATURES + prep.CHANGES},
                "ppg": base * 10, "papg": base * 20, "rest": rest}

    out = prep.matchup_features(side(1.0, 4), side(2.0, 20), wind=10.0, is_dome=0)
    assert set(out) == set(prep.MATCHUP_DERIVED)
    assert out["home_points_matchup"] == (10 + 40) / 2
    assert out["away_points_matchup"] == (20 + 20) / 2
    assert out["home_pass_matchup"] == 1 + 2 and out["combined_pace"] == 3
    assert (out["home_short_week"], out["away_short_week"]) == (1, 0)
    assert (out["home_rest_days"], out["away_rest_days"]) == (4, 14)
    assert out["wind_x_pass_rate"] == 15 and out["dome_x_pass_rate"] == 0


def test_steady_stats_shrink_toward_the_preseason_figure(master):
    log = prep.build_team_log(master)
    steady = prep.steady_stats(log)
    team = log[(log["team"] == "KC") & (log["season"] == 2022)]
    start = team["pre_ppg"].iloc[0]
    assert steady.loc[team.index[0], "ppg"] == pytest.approx(start)
    fifth = team.iloc[4]
    assert steady.loc[fifth.name, "ppg"] == pytest.approx(
        (4 * team["points_scored"].iloc[:4].mean() + 6 * start) / 10)


def test_context_uses_no_outcome_columns():
    names = prep.CONTEXT_FEATURES
    assert not set(names) & set(SCORE_TARGETS + BOX_TARGETS)
    assert not [c for c in names if "_post_" in c]


# ------------------------------------------------------- padding and scaling

def test_padding_is_on_the_left_and_stays_zero(splits):
    """A team's nth game of 2015 has n-1 real steps, at the end."""
    train = splits["train"]
    checked = 0
    for side in ("home", "away"):
        for games, steps in zip(train[f"{side}_seq_games"], train[f"{side}_seq"]):
            real = torch.tensor([bool(g) for g in games])
            assert real.tolist() == sorted(real.tolist())
            assert (steps[~real] == 0).all()
            assert (steps[real] != 0).any(dim=1).all()
            checked += int((~real).sum())
    assert checked == 32 * sum(range(1, 9))  # 8+7+...+1 blanks for each team


def test_scalers_are_fit_on_unpadded_train_rows(splits):
    train = splits["train"]
    steps = torch.cat([train["home_seq"], train["away_seq"]]).double()
    games = np.array(train["home_seq_games"] + train["away_seq_games"])
    flags = torch.tensor([c in prep.FLAGS for c in prep.CONTEXT_FEATURES])
    for values in (steps[torch.from_numpy(games != "")], train["context"][:, ~flags],
                   train["y_score"], train["y_box"]):
        values = values.double()
        assert torch.allclose(values.mean(0), torch.zeros(1).double(), atol=1e-4)
        assert torch.allclose(values.std(0, unbiased=False),
                              torch.ones(1).double(), atol=1e-4)


def test_flags_stay_zero_or_one(splits):
    """Scaling a rare flag would turn its 1s into huge inputs."""
    columns = [prep.CONTEXT_FEATURES.index(c) for c in prep.FLAGS]
    for name in SPLIT_NAMES:
        assert set(splits[name]["context"][:, columns].unique().tolist()) <= {0, 1}


# ------------------------------------------------------------- data loaders

def check_batch(batch, size, schema):
    seq = (size, schema["seq_len"], schema["team_feature_dim"])
    shapes = {"home_seq": seq, "away_seq": seq,
              "context": (size, schema["context_dim"]),
              "y_score": (size, 2), "y_score_raw": (size, 2),
              "y_box": (size, 10), "y_box_raw": (size, 10)}
    assert set(batch) == BATCH_KEYS
    assert len(batch["game_id"]) == size
    for key, shape in shapes.items():
        assert tuple(batch[key].shape) == shape, key
        assert batch[key].dtype == torch.float32, key
        assert torch.isfinite(batch[key]).all(), key


def test_batches_have_the_right_shapes_and_no_bad_values(loaders):
    *split_loaders, _, schema = loaders
    for name, loader in zip(SPLIT_NAMES, split_loaders):
        check_batch(next(iter(loader)), 64, schema)
        seen = 0
        for batch in loader:
            check_batch(batch, len(batch["game_id"]), schema)
            seen += len(batch["game_id"])
        assert seen == schema["split_counts"][name]


def test_only_train_is_shuffled(loaders, splits):
    order = {name: [g for batch in loader for g in batch["game_id"]]
             for name, loader in zip(SPLIT_NAMES, loaders)}
    for name in SPLIT_NAMES:
        saved = splits[name]["meta"]["game_id"]
        assert sorted(order[name]) == sorted(saved)
        assert (order[name] == saved) == (name != "train")


def test_seq_len_is_configurable(loaders):
    train, _, _, _, schema = ds.get_dataloaders(batch_size=16, seq_len=4)
    assert schema["seq_len"] == 4
    check_batch(next(iter(train)), 16, schema)
    # Asking for another length must not replace the saved files.
    assert json.loads(prep.SCHEMA.read_text(encoding="utf-8"))["seq_len"] == 8


def test_inverse_transform_recovers_raw_targets(loaders):
    *split_loaders, scalers, _ = loaders
    for loader in split_loaders:
        for batch in loader:
            score, box = ds.inverse_transform_predictions(
                batch["y_score"], batch["y_box"], scalers)
            assert torch.allclose(score, batch["y_score_raw"], rtol=0, atol=1e-3)
            assert torch.allclose(box, batch["y_box_raw"], rtol=0, atol=1e-3)


def test_inverse_transform_accepts_model_output(loaders):
    """Predictions still attached to the autograd graph must not raise."""
    score, box = ds.inverse_transform_predictions(
        torch.zeros(3, 2, requires_grad=True) * 1,
        torch.zeros(3, 10, requires_grad=True) * 1, loaders[3])
    assert 15 < score.mean() < 30  # scaled zero is the train average
    assert box.shape == (3, 10)


def test_v1_benchmark_week_is_in_the_test_split(loaders, schedules):
    week = schedules[(schedules["season"] == 2025) & (schedules["week"] == 11)]
    assert len(week) >= 13
    test_set = loaders[2].dataset
    index = {game_id: i for i, game_id in enumerate(test_set.meta["game_id"])}
    for game in week.itertuples():
        item = test_set[index[game.game_id]]
        assert item["game_id"] == game.game_id
        assert item["y_score_raw"].tolist() == [game.home_score, game.away_score]

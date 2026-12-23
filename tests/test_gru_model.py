"""Verification suite for the Phase 3 GRU, its benchmark and its adapter.

Needs the data files and a checkpoint: run prepare_nn_data.py and train.py first.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.model import prepare_nn_data as prep
from src.model.dataset import get_dataloaders
from src.model.evaluate import score_metrics
from src.model.extract_targets import BOX_STATS, BOX_TARGETS
from src.model.gru_model import NFLHybridGRU
from src.model.train import MAX_GRAD_NORM, multitask_loss, train_step
from src.sim.engine import SeasonSimulator
from src.sim.event_engine import EmpiricalEventEngine
from src.sim.gru_predictor import GRUScorePredictor
from src.sim.seeder import seed_league, set_strength_reference
from tests.sim_fixtures import make_league

SEASON = 2025


@pytest.fixture(scope="module")
def loaders():
    return get_dataloaders(batch_size=32)


@pytest.fixture(scope="module")
def schema(loaders):
    return loaders[4]


@pytest.fixture
def batch(loaders):
    torch.manual_seed(0)
    return next(iter(loaders[0]))


def forward(model, batch):
    return model(batch["home_seq"], batch["away_seq"], batch["context"])


def predictor_for(league=None, **kwargs):
    return GRUScorePredictor(league=league, **kwargs)


# ------------------------------------------------------------------- model

def test_forward_shapes_and_finite_values(schema, batch):
    torch.manual_seed(0)
    model = NFLHybridGRU.from_schema(schema)
    score, box = forward(model, batch)
    assert score.shape == (32, 2) and box.shape == (32, 10)
    assert torch.isfinite(score).all() and torch.isfinite(box).all()
    # An all-padding history (a team with no games) is a valid input too.
    empty = {**batch, "home_seq": torch.zeros_like(batch["home_seq"])}
    assert all(torch.isfinite(part).all() for part in forward(model, empty))


def test_home_and_away_share_one_encoder(schema, batch):
    model = NFLHybridGRU.from_schema(schema).eval()
    assert [n for n, m in model.named_modules() if isinstance(m, torch.nn.GRU)
            ] == ["encoder"]
    assert torch.equal(model.encode(batch["home_seq"]),
                       model.encode(batch["home_seq"].clone()))


def test_loss_weights_the_two_tasks():
    zeros, ones = torch.zeros(4, 2), torch.ones(4, 2)
    loss, score, box = multitask_loss(
        ones, torch.zeros(4, 10), zeros, torch.zeros(4, 10), 0.7, 0.3)
    assert (score.item(), box.item()) == (0.5, 0.0)
    assert loss.item() == pytest.approx(0.35)


def test_overfits_one_batch(schema, batch):
    torch.manual_seed(0)
    model = NFLHybridGRU.from_schema(schema)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    def loss():
        model.eval()
        with torch.no_grad():
            return multitask_loss(
                *forward(model, batch), batch["y_score"], batch["y_box"])[0].item()

    before = loss()
    for _ in range(100):
        train_step(model, batch, optimizer, "cpu")
    assert loss() < 0.3 * before


def test_gradients_are_clipped(schema, batch):
    torch.manual_seed(0)
    model = NFLHybridGRU.from_schema(schema)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    huge = {**batch, "y_score": batch["y_score"] + 1e4, "context":
            batch["context"] * 100}
    _, norm_before = train_step(model, huge, optimizer, "cpu")
    after = torch.norm(torch.stack(
        [p.grad.norm() for p in model.parameters()])).item()
    assert norm_before > MAX_GRAD_NORM
    assert after <= MAX_GRAD_NORM + 1e-4


def test_score_metrics_by_hand():
    predicted = [[24, 20], [17, 21], [20, 20]]
    actual = [[27, 17], [24, 10], [13, 16]]
    metrics = score_metrics(np.array(predicted), np.array(actual))
    assert metrics["win_accuracy"] == pytest.approx(100 * 1.5 / 3)
    assert metrics["margin_mae"] == pytest.approx((6 + 18 + 3) / 3)
    assert metrics["total_mae"] == pytest.approx((0 + 4 + 11) / 3)
    assert metrics["combined_error"] == pytest.approx(
        metrics["margin_mae"] + metrics["total_mae"])


# ----------------------------------------------------------------- adapter

def test_adapter_builds_the_same_inputs_as_training():
    """Week 1 of 2025 rebuilt from a seeded league matches the test tensors."""
    league = seed_league(SEASON)
    predictor = predictor_for(league)
    split = torch.load(prep.SPLITS, weights_only=True)["test"]
    meta = split["meta"]
    columns = [i for i, name in enumerate(prep.CONTEXT_FEATURES)
               if name.startswith("diff_") or name.endswith("_tier")]
    checked = 0
    for i, (season, week) in enumerate(zip(meta["season"], meta["week"])):
        if (season, week) != (SEASON, 1):
            continue
        home, away = (league.teams[meta[f"{s}_team"][i]] for s in ("home", "away"))
        home_seq, away_seq, context = predictor.build_inputs(home, away, {})
        torch.testing.assert_close(home_seq[0], split["home_seq"][i])
        torch.testing.assert_close(away_seq[0], split["away_seq"][i])
        torch.testing.assert_close(context[0, columns], split["context"][i, columns])
        checked += 1
    assert checked == 16


def test_history_comes_only_from_earlier_seasons():
    league = seed_league(2019)
    predictor_for(league)
    master = pd.read_parquet(prep.MASTER)
    log = prep.build_team_log(master[master["season"] < 2019])
    scored = prep.TEAM_FEATURES.index("points_scored")
    for code, team in league.teams.items():
        expected = log[log["team"] == code].tail(8)["points_scored"].tolist()
        assert [row[scored] for _, row in team.history] == expected


def test_short_histories_are_zero_padded():
    league = make_league()
    predictor = predictor_for()
    home, away = league.teams["KC"], league.teams["BUF"]
    assert (predictor.build_inputs(home, away, {})[0] == 0).all()
    predictor.record_result(home, away, {"week": 1}, 27, 20)
    home_seq = predictor.build_inputs(home, away, {})[0][0]
    assert (home_seq[:-1] == 0).all() and (home_seq[-1] != 0).any()


def test_recorded_game_lands_in_both_histories():
    league = make_league()
    predictor = predictor_for()
    home, away = league.teams["KC"], league.teams["BUF"]
    home.rolling_stats = {"ppg": 31.0, "games_played": 2}
    predictor.record_result(home, away, {"week": 3}, 27, 20)
    at = prep.TEAM_FEATURES.index
    own, other = home.history[-1][1], away.history[-1][1]
    assert (own[at("points_scored")], own[at("points_allowed")]) == (27, 20)
    assert (other[at("points_scored")], other[at("points_allowed")]) == (20, 27)
    assert (own[at("is_home")], other[at("is_home")]) == (1, 0)
    assert (own[at("pre_ppg")], own[at("games_played")]) == (31.0, 2)


def test_prediction_is_repeatable_and_noise_comes_from_rng():
    league = seed_league(SEASON)
    predictor = predictor_for(league)
    home, away = league.teams["KC"], league.teams["BUF"]

    def draw(seed):
        return predictor.predict_game_with_box(
            home, away, {}, np.random.default_rng(seed))

    assert draw(3) == draw(3)
    assert predictor.predict_game(home, away, {}, None) == predictor.predict_game(
        home, away, {}, None)
    assert len({draw(seed)[:2] for seed in range(30)}) > 20
    assert predictor.predict_game(home, away, {}, np.random.default_rng(3)) == draw(3)[:2]


def test_outputs_are_valid_football_scores_and_boxes():
    league = seed_league(SEASON)
    predictor = predictor_for(league)
    home, away = league.teams["KC"], league.teams["BUF"]
    rng = np.random.default_rng(0)
    for _ in range(500):
        h, a, box = predictor.predict_game_with_box(
            home, away, {"is_playoff": True}, rng)
        assert h != a and min(h, a) >= 0 and 1 not in (h, a)
        assert list(box) == BOX_TARGETS
        assert all(isinstance(v, int) and v >= 0 for v in box.values())
        for side, score in (("home", h), ("away", a)):
            assert 6 * (box[f"{side}_pass_tds"] + box[f"{side}_rush_tds"]) <= score


def test_neutral_site_has_no_home_side():
    league = seed_league(SEASON)
    predictor = predictor_for(league)
    home, away = league.teams["KC"], league.teams["BUF"]
    one, _ = predictor._expected(home, away, {"is_neutral": True})
    two, _ = predictor._expected(away, home, {"is_neutral": True})
    n = len(BOX_STATS)
    np.testing.assert_allclose(one[:2], two[1::-1], atol=1e-4)
    np.testing.assert_allclose(one[2:2 + n], two[2 + n:], atol=1e-3)


def test_injuries_cost_points():
    league = seed_league(SEASON)
    set_strength_reference(league)
    predictor = predictor_for(league)
    home, away = league.teams["KC"], league.teams["BUF"]
    healthy, _ = predictor._expected(home, away, {})
    for player in home.roster:
        if player.group == "QB":
            league.injure("KC", player, 3)
    hurt, _ = predictor._expected(home, away, {})
    assert hurt[0] < healthy[0] - 1


# --------------------------------------------------------------- simulator

class Recorder(GRUScorePredictor):
    """Keeps each game's box score as the engine sees it."""

    def predict_game_with_box(self, home, away, context, rng=None):
        result = super().predict_game_with_box(home, away, context, rng)
        self.results.append(result)
        return result


def simulate(seed, seasons=1):
    league = seed_league(SEASON)
    predictor = Recorder(league=league)
    predictor.results = []
    sim = SeasonSimulator(league, np.random.default_rng(seed),
                          events=EmpiricalEventEngine.from_file(),
                          predictor=predictor)
    return sim.simulate(seasons), predictor


def test_two_weeks_run_on_a_synthetic_league():
    league = make_league()
    sim = SeasonSimulator(league, np.random.default_rng(0),
                          predictor=predictor_for())
    games = sim._schedule(league.season)
    for week in (1, 2):
        sim.run_week(week, games)
    played = [g for g in games if g.home_score is not None]
    assert len(played) >= 28
    assert all(team.history for team in league.teams.values())


def test_seasons_keep_realistic_scoring():
    results, predictor = simulate(seed=1, seasons=4)
    for result in results:
        scores = np.array([[g.home_score, g.away_score] for g in result.games])
        assert len(scores) == 285 and result.champion
        assert (scores >= 0).all() and not (scores == 1).any()
        assert 20 < scores.mean() < 26  # real seasons: 21.8 to 24.8
        assert 7 < scores.std() < 13  # real seasons: about 10
    assert len(predictor.results) == 4 * 285
    assert all(v >= 0 for _, _, box in predictor.results for v in box.values())


def test_same_seed_same_season():
    def games(seed):
        return [(g.game_id, g.home_score, g.away_score)
                for g in simulate(seed)[0][0].games]

    assert games(5) == games(5) != games(6)

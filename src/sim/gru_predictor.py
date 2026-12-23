"""The trained GRU behind the simulator's ``ScorePredictor`` interface.

    predictor = GRUScorePredictor(league=seed_league(2025))
    sim = SeasonSimulator(league, rng, predictor=predictor)

Each ``Team.history`` holds its last games in the model's per-game features.
``seed_history`` fills it with real games from before the league's season, and
the engine adds every simulated game through ``record_result``. A team with
fewer games than the sequence length is padded with zeros, as in training.

Three things are handled by rule rather than learned:
* The model predicts a little low, and in a simulation its own scores become
  its history, so league scoring would sink season after season. Both teams get
  the same offset to hold the league at the training average, which leaves
  margins and winners alone (``scoring_anchor=False`` turns this off).
* It was never shown rosters, so injuries move its prediction by the same
  ``STRENGTH_POINTS`` per unit of lost lineup strength as the baseline uses
  (``injury_points=0`` turns this off).
* It has no neutral-site input, so a neutral game is averaged over both
  home/away assignments.

The scoring offset is learned from the games this predictor has recorded, so
use one predictor per simulated league.
"""

import json
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.model.extract_targets import BOX_STATS, POST_STATS
from src.model.gru_model import load_checkpoint
from src.model.prepare_nn_data import (
    DIFFERENTIALS, MASTER, PREGAME, SCALERS, SCHEMA, TEAM_FEATURES,
    build_team_log)
from src.model.train import CHECKPOINT
from src.sim.models import starter_value
from src.sim.predictor import BaselineScorePredictor, ScorePredictor

OVERTIME_CHANCE = 0.94  # share of level games that overtime settles
REST_DAYS = 7
ANCHOR_WINDOW = 256  # recorded games the scoring level is averaged over
ANCHOR_PRIOR = 32  # games' worth of "no offset needed" to start from


class GRUScorePredictor(ScorePredictor):
    def __init__(self, checkpoint=CHECKPOINT, scalers=SCALERS, schema=SCHEMA,
                 noise_scale=1.0,
                 injury_points=BaselineScorePredictor.STRENGTH_POINTS,
                 scoring_anchor=True, league=None):
        """``league``, if given, is passed to ``seed_history``."""
        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"{checkpoint}: run src/model/train.py first")
        self.model, saved = load_checkpoint(checkpoint)
        self.schema = json.loads(Path(schema).read_text(encoding="utf-8"))
        for key in ("seq_len", "team_features", "context_features",
                    "score_targets", "box_targets"):
            if saved[key] != self.schema[key]:
                raise ValueError(f"checkpoint and schema differ in {key}: "
                                 "rerun prepare_nn_data.py and train.py")
        self.seq_len = self.schema["seq_len"]
        fitted = joblib.load(scalers)
        self._scale = {
            name: (fitted[f"{name}_scaler"].mean_, fitted[f"{name}_scaler"].scale_)
            for name in ("team_seq", "context", "score", "box")}
        self._mean = np.concatenate([self._scale["score"][0], self._scale["box"][0]])
        self._std = np.concatenate([self._scale["score"][1], self._scale["box"][1]])
        # Stats missing from a team's rolling figures count as average.
        self._default = dict(zip(TEAM_FEATURES, self._scale["team_seq"][0]))

        covariance = saved["residual_cov"].numpy()
        self._noise = np.linalg.cholesky(
            covariance + 1e-6 * np.eye(len(covariance)))
        # How the box score moves, on average, when points move.
        per_point = covariance[2:, :2] @ np.linalg.inv(covariance[:2, :2])
        # Averaged with its home/away mirror image, so neither side is favoured.
        self._box_per_point = (
            per_point + np.roll(per_point, len(BOX_STATS), axis=0)[:, ::-1]) / 2
        self._post_coef = saved["post_stat_coef"].numpy()
        self.noise_scale = noise_scale
        self.injury_points = injury_points
        self._pending = {}  # (home, away) -> (box, level) predicted for that game
        # Mean points per team the model was trained on.
        self._anchor = (float(self._scale["score"][0].mean())
                        if scoring_anchor else None)
        self._levels = deque(maxlen=ANCHOR_WINDOW)
        if league is not None:
            self.seed_history(league)

    # -- history --------------------------------------------------------------

    def seed_history(self, league, master_path=MASTER):
        """Give every team its real games from seasons before ``league.season``."""
        self._levels.clear()
        self._pending.clear()
        master = pd.read_parquet(master_path)
        log = build_team_log(master[master["season"] < league.season])
        for code, team in league.teams.items():
            past = log[log["team"] == code].tail(self.seq_len)
            team.history = [(None, row) for row in
                            past[TEAM_FEATURES].to_numpy(float)]

    def record_result(self, home, away, context, home_score, away_score):
        """Add a finished game to both teams' histories.

        Call it before the teams' rolling stats take the game in.
        """
        pending = self._pending.pop((home.team, away.team), None)
        if pending is None:
            expected, level = self._expected(home, away, context)
            pending = self._finish_box(
                expected[2:], (home_score, away_score)), level
        box, level = pending
        self._levels.append(level)
        n = len(BOX_STATS)
        scores = (home_score, away_score)
        lines = [np.concatenate([
            [score], stats, np.concatenate([[1.0], [score], stats]) @ self._post_coef])
            for score, stats in zip(scores, (box[:n], box[n:]))]

        week = context.get("week")
        for team, own, other, is_home in ((home, *lines, 1.0),
                                          (away, *lines[::-1], 0.0)):
            games_played = team.rolling_stats.get("games_played", 0)
            last = team.history[-1][0] if team.history else None
            rest = REST_DAYS
            if games_played and week is not None and last is not None and week > last:
                rest = REST_DAYS * (week - last)
            pregame = [self._stat(team, name) for name in PREGAME]
            row = np.concatenate(
                [own, other, [is_home, rest, games_played], pregame])
            team.history = [*team.history, (week, row)][-self.seq_len:]

    # -- model inputs ---------------------------------------------------------

    def _stat(self, team, name):
        value = team.rolling_stats.get(name)
        return self._default[f"pre_{name}"] if value is None else value

    def _sequence(self, team) -> np.ndarray:
        """(seq_len, features), scaled, oldest first, zeros on the left."""
        steps = np.zeros((self.seq_len, len(TEAM_FEATURES)))
        rows = [row for _, row in team.history[-self.seq_len:]]
        if rows:
            mean, scale = self._scale["team_seq"]
            steps[-len(rows):] = (np.array(rows) - mean) / scale
        return steps

    def _context_vector(self, home, away, context) -> np.ndarray:
        temp, wind = context.get("temp"), context.get("wind")
        mean, scale = self._scale["context"]
        names = self.schema["context_features"]
        values = {
            "temp": mean[names.index("temp")] if temp is None else temp,
            "wind": mean[names.index("wind")] if wind is None else wind,
            "is_dome": float(context.get("is_dome", False)),
            "is_playoff": float(context.get("is_playoff", False)),
            "weather_imputed": 0.0,
            "h2h_shrunk_rate": context.get("h2h_shrunk_rate", 0.5),
            "h2h_sig_flag": float(context.get("h2h_sig_flag", 0)),
            "home_gm_aggressiveness_tier": home.gm_tier,
            "away_gm_aggressiveness_tier": away.gm_tier,
            "home_owner_meddling_tier": home.owner_tier,
            "away_owner_meddling_tier": away.owner_tier,
            **{f"diff_{name}": self._stat(home, name) - self._stat(away, name)
               for name in DIFFERENTIALS},
        }
        return (np.array([values[name] for name in names], float) - mean) / scale

    def build_inputs(self, home, away, context):
        """(home_seq, away_seq, context) as one-game float32 batches."""
        return tuple(
            torch.tensor(array, dtype=torch.float32).unsqueeze(0)
            for array in (self._sequence(home), self._sequence(away),
                          self._context_vector(home, away, context)))

    # -- prediction -----------------------------------------------------------

    @torch.no_grad()
    def _model_output(self, home, away, context) -> np.ndarray:
        """12 values in real units: home, away, then the ten box stats."""
        score, box = self.model(*self.build_inputs(home, away, context))
        scaled = torch.cat([score, box], dim=1)[0].double().numpy()
        return scaled * self._std + self._mean

    def _offset(self) -> float:
        """Points to add to each team so the league keeps its scoring level."""
        if self._anchor is None:
            return 0.0
        games = len(self._levels)
        level = ((sum(self._levels) + ANCHOR_PRIOR * self._anchor)
                 / (games + ANCHOR_PRIOR))
        return self._anchor - level

    def _expected(self, home, away, context):
        """(12 expected values, the model's own mean points for this game)."""
        values = self._model_output(home, away, context)
        if context.get("is_neutral"):
            flipped = dict(context, h2h_shrunk_rate=1 - context.get(
                "h2h_shrunk_rate", 0.5))
            other = self._model_output(away, home, flipped)
            n = len(BOX_STATS)
            swapped = np.concatenate(
                [other[1::-1], other[2 + n:], other[2:2 + n]])
            values = (values + swapped) / 2
        level = float(values[:2].mean())
        shift = np.full(2, self._offset())
        if self.injury_points:
            shift = shift + self._injury_shift(home, away)
        values = values + np.concatenate([shift, self._box_per_point @ shift])
        return values, level

    def _injury_shift(self, home, away) -> np.ndarray:
        """Points [home, away] gain or lose from who is unavailable."""
        lost = []
        for team in (home, away):
            active = team.get_active_strength()
            reference = team.strength_reference or {}
            lost.append({
                side: active[side] - (
                    starter_value(team.roster, side) / reference[side]
                    if reference.get(side) else 1.0)
                for side in ("offense", "defense")})
        home_lost, away_lost = lost
        return self.injury_points * np.array([
            home_lost["offense"] - away_lost["defense"],
            away_lost["offense"] - home_lost["defense"]])

    @staticmethod
    def _finish_box(box, scores) -> np.ndarray:
        """Whole, non-negative stats with no more touchdowns than points allow."""
        box = np.maximum(np.rint(box), 0).astype(int)
        n = len(BOX_STATS)
        passing, rushing = BOX_STATS.index("pass_tds"), BOX_STATS.index("rush_tds")
        for side, score in enumerate(scores):
            start = side * n
            while 6 * (box[start + passing] + box[start + rushing]) > score:
                larger = max((start + passing, start + rushing), key=box.__getitem__)
                box[larger] -= 1
        return box

    def predict_game_with_box(self, home, away, context, rng=None):
        """(home_score, away_score, box dict).

        With ``rng`` the 12 values share one draw of the validation error, so a
        high score comes with a big box score. Without it the result is the
        model's expectation, rounded.
        """
        expected, level = self._expected(home, away, context)
        values = expected
        if rng is not None and self.noise_scale:
            values = expected + self.noise_scale * (
                self._noise @ rng.standard_normal(len(expected)))
        scores = [max(0, int(round(float(v)))) for v in values[:2]]
        scores = [0 if s == 1 else s for s in scores]  # 1 point cannot happen

        if scores[0] == scores[1] and (
                context.get("is_playoff") or rng is None
                or rng.random() < OVERTIME_CHANCE):
            chance = 0.5 + (expected[0] - expected[1]) / 40
            home_wins = chance >= 0.5 if rng is None else rng.random() < chance
            scores[0 if home_wins else 1] += 3

        box = self._finish_box(values[2:], scores)
        self._pending[home.team, away.team] = box, level
        names = self.schema["box_targets"]
        return scores[0], scores[1], {
            name: int(value) for name, value in zip(names, box)}

    def predict_game(self, home, away, context, rng=None):
        return self.predict_game_with_box(home, away, context, rng)[:2]

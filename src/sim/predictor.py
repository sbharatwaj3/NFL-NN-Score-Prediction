"""Score prediction hook. Phase 4 swaps in the GRU by subclassing this."""

from abc import ABC, abstractmethod

import numpy as np

from src.sim.models import Team


class ScorePredictor(ABC):
    @abstractmethod
    def predict_game(self, home: Team, away: Team, context: dict,
                     rng: np.random.Generator) -> tuple[int, int]:
        """Return (home_score, away_score).

        ``context`` keys (all optional): is_playoff, is_neutral, is_dome, temp,
        wind, week, h2h_shrunk_rate (home coach's side). Draw randomness only
        from ``rng``. A playoff game must not end level.
        """

    def start_season(self, league, rng: np.random.Generator) -> None:
        """Called once before each season's first game.

        Predictors that draw something for a whole season override this.
        """

    def record_result(self, home: Team, away: Team, context: dict,
                      home_score: int, away_score: int) -> None:
        """Told each final score before the teams' stats take the game in.

        Predictors that keep their own history override this.
        """


class BaselineScorePredictor(ScorePredictor):
    """Rolling PPG and EPA, injuries, home field and Gaussian noise."""

    LEAGUE_PPG = 22.5
    PLAYS_PER_GAME = 60  # turns EPA per play into points
    PRIOR_GAMES = 6  # weight of the preseason figure against this season's
    STRENGTH_POINTS = 12.0  # points per 1.0 of lineup strength
    HOME_EDGE = 1.0  # added to the home side and taken from the visitor
    H2H_POINTS = 2.0
    NOISE_SD = 9.5

    def _stat(self, team, name):
        """This season's value, shrunk toward the preseason one while young."""
        current = team.rolling_stats.get(name)
        prior = team.preseason_stats.get(name, current)
        if current is None:
            current = prior
        if current is None:
            return self.LEAGUE_PPG if name in ("ppg", "papg") else 0.0
        games = team.rolling_stats.get("games_played", 0)
        return (games * current + self.PRIOR_GAMES * prior) / (games + self.PRIOR_GAMES)

    def expected_points(self, offense, defense, attack, resist):
        from_points = (self._stat(offense, "ppg") + self._stat(defense, "papg")) / 2
        from_epa = self.LEAGUE_PPG + self.PLAYS_PER_GAME * (
            self._stat(offense, "off_epa") + self._stat(defense, "def_epa")) / 2
        return (0.7 * from_points + 0.3 * from_epa
                + self.STRENGTH_POINTS * (attack - 1)
                - self.STRENGTH_POINTS * (resist - 1))

    def predict_game(self, home, away, context, rng):
        home_now, away_now = home.get_active_strength(), away.get_active_strength()
        expected_home = self.expected_points(
            home, away, home_now["offense"], away_now["defense"])
        expected_away = self.expected_points(
            away, home, away_now["offense"], home_now["defense"])

        edge = 0.0 if context.get("is_neutral") else self.HOME_EDGE
        edge += self.H2H_POINTS * (context.get("h2h_shrunk_rate", 0.5) - 0.5)
        wind = 1.5 if (context.get("wind") or 0) > 15 else 0.0
        means = np.array([expected_home + edge - wind, expected_away - edge - wind])

        scores = [max(0, int(round(s))) for s in rng.normal(means, self.NOISE_SD)]
        scores = [0 if s == 1 else s for s in scores]  # 1 point cannot happen
        # Overtime settles nearly every level game, and every playoff one.
        if scores[0] == scores[1] and (context.get("is_playoff") or rng.random() < 0.94):
            winner = 0 if rng.random() < 0.5 + (means[0] - means[1]) / 40 else 1
            scores[winner] += 3
        return scores[0], scores[1]

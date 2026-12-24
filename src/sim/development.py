"""Players get better and worse: the impact buckets inside the simulator.

Before each season every player's outlook is worked out from his career so far,
exactly as for real players (``src/data/player_outlook.py``), and one of the five
buckets is drawn from it: "very negative" to "very positive". The draw decides how
well he plays that year, and so what the score model is told. The league cannot see it:
teams sign and trade on his outlook blended with the games he has played, so they
find out about a collapse or a breakout as the season goes on.

A player traded during the season gets a new draw for his new team.

    sim = SeasonSimulator(league, rng, ..., development=PlayerDevelopment.from_file())
"""

import numpy as np

from src.data.player_outlook import (
    BUCKETS, FORM_DECAY, FORM_PRIOR_GAMES, OutlookModel, predictors)
from src.data.player_value import VALUE_GROUPS

SEASON_GAMES = 16
MIN_CAP_SHARE = 0.004  # about a minimum salary


class PlayerDevelopment:
    def __init__(self, model: OutlookModel):
        self.model = model

    @classmethod
    def from_file(cls, *path):
        return cls(OutlookModel.from_file(*path))

    # -- the calendar ---------------------------------------------------------

    def start_season(self, league, rng):
        """Set every player's outlook and draw his bucket for the season."""
        players = [(code, p) for code in sorted(league.teams)
                   for p in league.teams[code].roster]
        players += [(None, p) for p in league.free_agents]
        for code, player in players:
            player.new_team = code is not None and player.last_team not in (None, code)
            player.traded = player.traded and player.new_team
        self._draw([p for _, p in players], rng)

    def end_season(self, league):
        """Close the books: this season becomes part of every player's form."""
        rostered = [(code, p) for code in league.teams for p in league.teams[code].roster]
        for code, player in rostered + [(None, p) for p in league.free_agents]:
            surprise = 0.0
            if player.value_games > 0:
                player.form_total = FORM_DECAY * player.form_total + player.value_total
                player.form_games = FORM_DECAY * player.form_games + player.value_games
                surprise = player.value_total / player.value_games - player.outlook
            if player.group in VALUE_GROUPS:
                # Playing better or worse than expected moves next year's role.
                shift = self.model.params["role_shift"] * surprise * min(
                    player.value_games / SEASON_GAMES, 1.0)
                player.impact_rating = round(
                    min(0.98, max(0.02, player.impact_rating + shift)), 3)
            player.missed = max(0.0, 1 - player.snap_games / SEASON_GAMES)
            player.last_team = code
            player.traded = False
            player.value_total = player.value_games = 0.0

    def after_trade(self, players, rng):
        """New surroundings: redraw how the season goes for traded players."""
        for player in players:
            player.new_team = player.traded = True
        self._draw(players, rng)

    # -- one draw -------------------------------------------------------------

    def _draw(self, players, rng):
        players = [p for p in players if p.group in VALUE_GROUPS]
        if not players:
            return
        market = self.model.params["market"]
        for p in players:
            if p.new_deal:
                level, by_impact, by_form = market[
                    "rookie" if p.years_exp == 0 else p.group]
                p.cap_share = max(MIN_CAP_SHARE, level + by_impact * p.impact_rating
                                  + by_form * p.form)
                p.rookie_deal = p.years_exp == 0
                p.new_deal = False
        group = np.array([p.group for p in players])
        columns = np.array([
            (p.impact_rating, p.form, p.form_games, p.age, p.contract_years_left <= 1,
             p.rookie_deal, p.cap_share, p.new_team, p.traded, p.missed)
            for p in players], float).T
        chances = self.model.probabilities(group, predictors(group, *columns))
        outlook = self.model.expected(group, chances)
        buckets, values = self.model.draw(group, chances, rng)
        for p, expected, bucket, value in zip(
                players, outlook.tolist(), buckets.tolist(), values.tolist()):
            p.outlook, p.bucket, p.season_value = expected, BUCKETS[bucket], value


def attach_careers(league, season, finished=False):
    """Give the league's real players their real careers.

    Before ``season``, or with ``finished`` after it: then ``season`` itself is
    still on the books, for ``end_season`` to close.
    """
    import pandas as pd

    from src.data.player_outlook import GAMES, contracts_before, form, traded_before
    from src.data.player_value import season_values

    if not GAMES.exists():
        return
    history = season_values(_read(GAMES)).sort_values("season")
    history = history[history["season"] <= season - (not finished)]
    this_year = history[history["season"] == season].set_index("gsis_id")
    past = history[history["season"] < season]
    careers = {player: list(zip(rows["value"], rows["weight"]))
               for player, rows in past.groupby("gsis_id")}
    last = past[past["season"] == season - 1].set_index("gsis_id")
    contracts = contracts_before(season)
    traded = traded_before(season)
    ids = _read(GAMES.parents[1] / "raw" / "rosters_weekly.parquet",
                      ("gsis_id", "pfr_id")).dropna().drop_duplicates("gsis_id")
    traded = set(ids.loc[ids["pfr_id"].isin(traded), "gsis_id"])
    pools = [(code, team.roster) for code, team in league.teams.items()]
    for code, pool in pools + [(None, league.free_agents)]:
        for p in pool:
            key = p.player_id
            seasons = careers.get(key, [])
            value, games = form(seasons)
            p.form_games = games
            p.form_total = value * (games + FORM_PRIOR_GAMES)
            if key in contracts.index:
                deal = contracts.loc[key]
                p.cap_share = float(deal["cap_share"])
                p.rookie_deal = bool(deal["rookie_deal"])
                p.contract_years_left = (
                    1 if deal["contract_year"] else max(p.contract_years_left, 2))
            else:
                p.cap_share, p.rookie_deal = 0.0, False
                p.contract_years_left = 1
            p.new_deal = False
            played = float(last["games"].get(key, 0.0))
            p.missed = max(0.0, 1 - played / SEASON_GAMES) if p.years_exp else 0.0
            p.last_team = last["team"].get(key)
            p.traded = key in traded
            if finished and key in this_year.index:
                row = this_year.loc[key]
                p.value_total = float(row["value"] * row["weight"])
                p.value_games = float(row["weight"])
                p.snap_games = int(row["games"])
                p.last_team = row["team"]
    # The outlook is known in advance; only the draw needs the simulator's rng.
    outlook = _read(GAMES.with_name("player_outlook.parquet"),
                          ("gsis_id", "season", "expected"))
    outlook = outlook[outlook["season"] == season].set_index("gsis_id")["expected"]
    for _, pool in pools + [(None, league.free_agents)]:
        for p in pool:
            p.outlook = float(outlook.get(p.player_id, p.outlook))
            p.season_value = p.outlook


def _read(path, columns=None):
    from src.sim import seeder  # it imports this module
    return seeder._read(path, columns)

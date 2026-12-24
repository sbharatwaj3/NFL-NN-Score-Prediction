"""The contract between the simulator and the probability models.

HOW TO PLUG IN (Person B)
-------------------------
Subclass ``EventEngine``, implement its four methods, and pass an instance to
``SeasonSimulator(league, rng, events=YourEngine())``. Nothing else changes.

Rules every implementation must follow:

1. Draw all randomness from the ``rng`` argument. No ``random``, no
   ``np.random.*`` globals, no clock. Do not iterate over sets (their order
   differs between runs); iterate lists, or ``sorted(league.teams)``.
2. Change state only through ``LeagueState``: ``injure``, ``retire``, ``sign``,
   ``release``, ``trade``, ``new_player``, ``hire_coach``, ``hire_gm``. For rookies, append the player from
   ``new_player`` to a roster yourself.
3. Return every ``SimEvent`` for what you changed, in order. The helpers build
   the event for you but do not log it; the engine appends your list to
   ``league.event_log``.
4. Payloads must be JSON-serialisable: convert NumPy numbers with ``int()`` or
   ``float()``.
5. Never set ``wins``, ``losses``, points, ``rolling_stats``, scores or the
   schedule; those belong to the engine.

What you may read: ``league.season``, ``week``, ``day``, ``activity``,
``teams`` (rosters, records, ``rolling_stats``, ``head_coach``, ``gm_tier``,
``owner_tier``), ``free_agents`` and ``schedule``.
"""

from abc import ABC, abstractmethod

import numpy as np

from src.sim.models import LeagueState, SimEvent


class EventEngine(ABC):
    @abstractmethod
    def roll_injuries(self, league: LeagueState, day: str,
                      playing_teams: list[str],
                      rng: np.random.Generator) -> list[SimEvent]:
        """Decide new injuries for the players of ``playing_teams`` only.

        Args:
            day: "Mon" ... "Sun" (same as ``league.day``).
            playing_teams: sorted team codes exposed to injury right now.
            ``league.activity`` says why: "game" (they have just played) or
            "practice" (they practise today).

        Only injure players who are ``player.available`` and not already
        Questionable. Call ``league.injure(team, player, weeks)``:
            weeks == 0  -> "Questionable" (the engine settles it on Friday,
                           so use it for practice injuries only)
            1..7        -> "Out", misses that many weeks
            >= 8        -> "IR"; use a number like 18 for season-ending
        The engine handles recovery; never heal players here.

        Returns: one INJURY event per injury.
        """

    @abstractmethod
    def roll_trades(self, league: LeagueState, week: int,
                    rng: np.random.Generator) -> list[SimEvent]:
        """Trades for this week. Called on Tuesdays of regular-season weeks 1-8.

        Use ``league.trade(team_a, player_a, team_b, player_b)`` so roster
        sizes stay the same. Keep each team at or above ``ROSTER_MINIMUMS``
        (swapping players of the same position group does this).

        Returns: one TRADE event per trade.
        """

    def roll_offseason_trades(self, league: LeagueState,
                              rng: np.random.Generator) -> list[SimEvent]:
        """Trades between seasons, after re-signings and before free agency.

        Optional, with the same rules as ``roll_trades``. The records are still
        those of the season just played.
        """
        return []

    def roll_staff_changes(self, league: LeagueState,
                           rng: np.random.Generator) -> list[SimEvent]:
        """Coaches and general managers fired and replaced after a season.

        Optional. Called first in the offseason, while the records are still those
        of the season just played.
        """
        return []

    @abstractmethod
    def roll_retirements(self, league: LeagueState, is_offseason: bool,
                         rng: np.random.Generator) -> list[SimEvent]:
        """Retirements. Called each Tuesday in season (``is_offseason=False``)
        and once per offseason (``True``), after ages have gone up.

        Use ``league.retire(team, player)``, or ``league.retire(None, player)``
        for a free agent. Do not replace retired players: the engine signs
        replacements.

        Returns: one RETIREMENT event per retirement.
        """

    @abstractmethod
    def run_rookie_draft(self, league: LeagueState,
                         rng: np.random.Generator) -> list[SimEvent]:
        """Add a draft class. Called once per offseason, before the season's
        standings are reset (use them for draft order) and with ``league.season``
        still set to the season just played.

        Create players with ``league.new_player(position, impact, age,
        contract_years)`` and append each to a team's roster. Rosters may go
        over 53; the engine cuts them down afterwards.

        Returns: one DRAFT event per pick.
        """


class StubEventEngine(EventEngine):
    """Placeholder probabilities: plausible in shape, not estimated from data."""

    GAME_INJURY_RATE = 0.022
    PRACTICE_INJURY_RATE = 0.002
    # (chance, fewest weeks, most weeks) for an injury that costs games.
    INJURY_TIERS = ((0.60, 1, 2), (0.30, 3, 6), (0.10, 18, 18))
    TRADE_RATE = 0.25
    RETIREMENT_MIDPOINTS = {"QB": 39, "K": 40, "P": 40, "LS": 40, "RB": 31}
    DEFAULT_MIDPOINT = 34
    IN_SEASON_RETIREMENT_SCALE = 0.002
    DRAFT_ROUNDS = 7
    ROUND_IMPACT = (0.55, 0.40, 0.28, 0.18, 0.13, 0.09, 0.06)
    DRAFT_MIX = {"QB": 0.05, "RB": 0.08, "WR": 0.14, "TE": 0.06, "OL": 0.18,
                 "DL": 0.17, "LB": 0.11, "DB": 0.19, "K": 0.01, "P": 0.01}

    def roll_injuries(self, league, day, playing_teams, rng):
        in_game = league.activity == "game"
        rate = self.GAME_INJURY_RATE if in_game else self.PRACTICE_INJURY_RATE
        events = []
        for code in playing_teams:
            players = [p for p in league.teams[code].roster
                       if p.injury_status == "Healthy"]
            for player, draw in zip(players, rng.random(len(players))):
                if draw >= rate:
                    continue
                if not in_game and rng.random() < 0.5:
                    weeks = 0
                else:
                    tier = rng.choice(3, p=[t[0] for t in self.INJURY_TIERS])
                    _, low, high = self.INJURY_TIERS[tier]
                    weeks = rng.integers(low, high + 1)
                events.append(league.injure(code, player, weeks))
        return events

    def roll_trades(self, league, week, rng):
        if week > 8 or rng.random() >= self.TRADE_RATE:
            return []
        teams = [league.teams[c] for c in sorted(league.teams)]
        sellers = [t for t in teams if t.win_pct < 0.4 and t.wins + t.losses]
        buyers = [t for t in teams if t.win_pct > 0.5]
        if not sellers or not buyers:
            return []
        seller = sellers[rng.integers(len(sellers))]
        buyer = buyers[rng.integers(len(buyers))]
        expiring = sorted(
            (p for p in seller.roster
             if p.contract_years_left <= 1 and p.available),
            key=lambda p: -p.impact_rating)
        for player in expiring:
            returns = [p for p in buyer.roster if p.group == player.group]
            if returns:
                back = min(returns, key=lambda p: p.impact_rating)
                return [league.trade(seller.team, player, buyer.team, back)]
        return []

    def roll_retirements(self, league, is_offseason, rng):
        scale = 1.0 if is_offseason else self.IN_SEASON_RETIREMENT_SCALE
        pools = [(c, league.teams[c].roster) for c in sorted(league.teams)]
        if is_offseason:
            pools.append((None, league.free_agents))
        events = []
        for code, pool in pools:
            players = list(pool)
            ages = np.array([p.age for p in players])
            middle = np.array([self.RETIREMENT_MIDPOINTS.get(
                p.group, self.DEFAULT_MIDPOINT) for p in players])
            chance = scale / (1 + np.exp(-(ages - middle) / 1.2))
            for player, draw, p in zip(players, rng.random(len(players)), chance):
                if draw < p:
                    events.append(league.retire(code, player))
        return events

    def run_rookie_draft(self, league, rng):
        order = sorted(league.teams.values(), key=lambda t: (
            t.win_pct, t.points_for - t.points_against, t.team))
        positions = list(self.DRAFT_MIX)
        mix = np.array(list(self.DRAFT_MIX.values()))
        events, pick = [], 0
        for round_number in range(1, self.DRAFT_ROUNDS + 1):
            for team in order:
                pick += 1
                position = positions[rng.choice(len(positions), p=mix / mix.sum())]
                impact = np.clip(rng.normal(
                    self.ROUND_IMPACT[round_number - 1], 0.08), 0.02, 0.9)
                player = league.new_player(position, impact, 22, contract_years=4)
                team.roster.append(player)
                events.append(league.event(
                    "DRAFT", team.team,
                    f"{team.team} draft {player.name} (round {round_number}, "
                    f"pick {pick})", player_id=player.player_id,
                    round=round_number, pick=pick, position=position))
        return events

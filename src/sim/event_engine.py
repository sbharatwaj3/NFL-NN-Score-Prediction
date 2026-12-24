"""Data-fitted injuries, trades, retirements and rookie drafts for the simulator.

    from src.sim.event_engine import EmpiricalEventEngine
    sim = SeasonSimulator(league, rng, events=EmpiricalEventEngine.from_file())

Follows the rules in events_interface.py. Run src/sim/fit_event_models.py once
to create the parameter file.
"""

import json
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.data.rookie_impact import capital_bucket
from src.sim.events_interface import EventEngine
from src.sim.positions import POSITIONS, position_bucket

PARAMS_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "processed" / "event_params.json"
)

# Longer than any season, playoffs included; the offseason clears it.
SEASON_ENDING_WEEKS = 30
TRADE_WEEKS = 8
SEASON_TUESDAYS = 23  # regular season plus playoffs, for in-season retirements


def load_params(path=PARAMS_PATH) -> dict:
    """The fitted parameters. An outdated file would quietly drop newer rules."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run `python src/sim/fit_event_models.py`")
    params = json.loads(path.read_text(encoding="utf-8"))
    if "staff" not in params or "by_role" not in params["retirements"]:
        raise ValueError(
            f"{path} is outdated; run `python src/sim/fit_event_models.py` again")
    return params


@lru_cache(maxsize=None)
def rate_bucket(position: str) -> str:
    """Parameter bucket for a player.

    Simulator rosters label most defensive backs ``DB``, which does not say
    cornerback or safety, so those have pooled parameters of their own.
    """
    return "DB" if position == "DB" else position_bucket(position)


def _losing(team) -> bool:
    return bool(team.wins + team.losses + team.ties) and team.win_pct < 0.4


def _choose(rng, weights) -> int:
    weights = np.asarray(weights, dtype=float)
    return int(rng.choice(len(weights), p=weights / weights.sum()))


class EmpiricalEventEngine(EventEngine):
    def __init__(self, params: dict):
        self.params = params
        self._retirement_chances = {}
        self._injury_chances = {}  # the same few thousand cases come up all season

    @classmethod
    def from_file(cls, path=PARAMS_PATH):
        return cls(load_params(path))

    # ------------------------------------------------------------- injuries
    def injury_probability(self, player, in_game: bool, starter=True) -> float:
        """Chance this roll hurts the player, Questionable knocks included.

        ``starter`` matters for quarterbacks only: backups hardly ever play.
        """
        key = player.position, player.impact_rating, player.age, in_game, starter
        chance = self._injury_chances.get(key)
        if chance is None:
            chance = self._injury_chances[key] = self._injury_chance(
                player, in_game, starter)
        return chance

    def _injury_chance(self, player, in_game, starter) -> float:
        model = self.params["injuries"]
        fraction = model["practice_fraction"]
        # The fitted rate is for a whole week: one game plus the practices.
        if player.group == "QB":
            workload = 1.0 if starter else model["qb_backup_multiplier"]
        else:
            workload = np.interp(player.impact_rating, model["workload_points"],
                                 model["workload_multiplier"])
        game = (model["base_rate"][rate_bucket(player.position)] * workload
                * np.interp(player.age, model["age_points"],
                            model["age_multiplier"])
                / (1 + model["practice_days_per_week"] * fraction))
        if in_game:
            return float(game)
        # Most Questionable players still play, so roll more knocks than the
        # fitted rate of injuries that cost a game.
        share = model["questionable_share"]
        return float(game * fraction
                     / ((1 - share) + share * model["questionable_miss"]))

    def roll_injuries(self, league, day, playing_teams, rng):
        model = self.params["injuries"]
        in_game = league.activity == "game"
        events = []
        for code in playing_teams:
            roster = league.teams[code].roster
            starter = min((p for p in roster if p.group == "QB" and p.available),
                          key=lambda p: (-p.impact_rating, p.player_id), default=None)
            for player in roster:
                # Out, IR and already-Questionable players are not rolled again.
                if player.injury_status != "Healthy":
                    continue
                if rng.random() >= self.injury_probability(
                        player, in_game, player is starter):
                    continue
                if not in_game and rng.random() < model["questionable_share"]:
                    weeks = 0
                else:
                    weeks = self._weeks_out(player, in_game, rng)
                events.append(league.injure(code, player, weeks))
        return events

    def _weeks_out(self, player, in_game, rng) -> int:
        model = self.params["injuries"]
        tiers = (model["tier_probs_game"][rate_bucket(player.position)]
                 if in_game else model["tier_probs_practice"])
        tier = _choose(rng, tiers) + 1
        if tier == 3:
            return SEASON_ENDING_WEEKS
        durations = model["durations"][str(tier)]
        return int(list(durations)[_choose(rng, list(durations.values()))])

    # --------------------------------------------------------------- trades
    def roll_trades(self, league, week, rng):
        """Swaps within a position group on the Tuesdays of weeks 1-8."""
        if not 1 <= week <= TRADE_WEEKS:
            return []
        model = self.params["trades"]
        return self._roll(league, model["per_season"] * model["week_share"][week - 1],
                          rng)

    def roll_offseason_trades(self, league, rng):
        """Player-for-player deals between seasons, by the same rules."""
        return self._roll(league, self.params["trades"]["per_offseason"], rng)

    def _roll(self, league, expected, rng):
        count = rng.poisson(expected)
        events, moved = [], set()
        for _ in range(count):
            event = self._trade(league, rng, moved)
            if event:
                events.append(event)
        return events

    def _trade(self, league, rng, moved):
        model = self.params["trades"]
        aggressiveness = model["aggressiveness_multiplier"]
        codes = sorted(league.teams)

        def movable(player):
            return (player.injury_status == "Healthy"
                    and player.player_id not in moved)

        candidates, weights = [], []
        edges = model["load_edges"][1:-1]
        by_position, by_load = model["position_multiplier"], model["load_multiplier"]
        for code in codes:
            team = league.teams[code]
            team_weight = aggressiveness[str(team.gm_tier)]
            if _losing(team):
                team_weight *= model["seller_multiplier"]
            for player in team.roster:
                if not movable(player):
                    continue
                weight = (team_weight * by_position[rate_bucket(player.position)]
                          * by_load[bisect_left(edges, player.impact_rating)])
                if player.contract_years_left == 1:
                    weight *= model["expiring_multiplier"]
                candidates.append((code, player))
                weights.append(weight)
        if not candidates:
            return None
        seller, player = candidates[_choose(rng, weights)]

        buyers, weights = [], []
        for code in codes:
            if code == seller:
                continue
            team = league.teams[code]
            group = [p for p in team.roster if p.group == player.group]
            healthy = [p for p in group if movable(p)]
            # The buyer sends a depth player back and keeps its starter.
            if len(group) < 2 or not healthy:
                continue
            best = max(p.appeal for p in group)
            weight = (aggressiveness[str(team.gm_tier)]
                      * (1 + max(0.0, player.appeal - best)))
            if _losing(team):
                weight *= model["losing_buyer_multiplier"]
            buyers.append(
                (code, min(healthy, key=lambda p: (p.appeal, p.player_id))))
            weights.append(weight)
        if not buyers:
            return None
        buyer, depth = buyers[_choose(rng, weights)]
        moved.update((player.player_id, depth.player_id))
        return league.trade(seller, player, buyer, depth)

    # --------------------------------------------------- coaches and managers
    def roll_staff_changes(self, league, rng):
        """The worse the last two seasons, the likelier a firing. Owners stay."""
        model = self.params.get("staff")
        if model is None:
            return []
        events = []
        for code in sorted(league.teams):
            team = league.teams[code]
            recent = (model["this_season_weight"] * team.win_pct
                      + (1 - model["this_season_weight"]) * team.prior_win_pct)
            coach, gm, tier = rng.random(3)
            for draw, kind in ((coach, "coach"), (gm, "gm")):
                intercept, slope = model[kind]
                if draw >= 1 / (1 + np.exp(-(intercept + slope * recent))):
                    continue
                if kind == "coach":
                    events.append(league.hire_coach(code))
                else:
                    shares = np.cumsum([model["new_gm_tiers"][str(t)] for t in (1, 2, 3)])
                    events.append(league.hire_gm(
                        code, 1 + min(int(np.searchsorted(shares, tier)), 2)))
        return events

    # ---------------------------------------------------------- retirements
    def retirement_probability(self, position: str, age: int, impact=None) -> float:
        """Chance of leaving the league after a season at this age.

        With ``impact``, depth players leave much sooner than starters. Quarterbacks
        and specialists follow their position's curve whatever their snaps.
        """
        model = self.params["retirements"]
        bucket = rate_bucket(position)
        if bucket in ("QB", "ST") or "by_role" not in model:
            impact = None
        key = bucket, age, impact
        chance = self._retirement_chances.get(key)
        if chance is None:
            if impact is None:
                intercept, slope = model["curves"][bucket]
                score = intercept + slope * age
            else:
                score = np.dot(model["by_role"], (1, age, impact))
            chance = self._retirement_chances[key] = float(1 / (1 + np.exp(-score)))
        return chance

    def roll_retirements(self, league, is_offseason, rng):
        """Full curve in the offseason; a rare trickle on in-season Tuesdays."""
        pools = [(code, league.teams[code].roster) for code in sorted(league.teams)]
        # The curve is in the age during the season just played, and the engine
        # has already added a year by the offseason call.
        years_back = 0
        if is_offseason:
            pools.append((None, league.free_agents))
            years_back = 1
        players = [(code, p) for code, pool in pools for p in pool]
        # In season only the odd veteran retires; depth players leave in summer.
        chances = [self.retirement_probability(
            p.position, p.age - years_back, p.impact_rating if is_offseason else None)
            for _, p in players]
        scale = 1.0
        if not is_offseason:
            expected = sum(chances)
            if expected == 0:
                return []
            scale = (self.params["retirements"]["midseason_per_season"]
                     / (SEASON_TUESDAYS * expected))
        draws = rng.random(len(players))
        return [league.retire(code, player)
                for (code, player), chance, draw in zip(players, chances, draws)
                if draw < chance * scale]

    # --------------------------------------------------------------- rookies
    def run_rookie_draft(self, league, rng):
        """Seven rounds, worst record first; the engine cuts rosters afterwards."""
        model = self.params["draft"]
        ages = model["age_distribution"]
        specialists = model["specialist_mix"]
        order = sorted(league.teams, key=lambda code: (
            league.teams[code].win_pct,
            league.teams[code].points_for - league.teams[code].points_against,
            code))
        events, overall = [], 0
        for round_ in range(1, 8):
            history = model["picks_per_round"][str(round_)]
            size = int(history[int(rng.integers(len(history)))])
            picks = list(order)
            # Compensatory picks go on the end; forfeited picks drop out.
            extra = size - len(order)
            picks += [order[int(rng.integers(len(order)))] for _ in range(extra)]
            for _ in range(-extra):
                picks.pop(int(rng.integers(len(picks))))
            positions = model["position_by_round"][str(round_)]
            for number, code in enumerate(picks, start=1):
                overall += 1
                position = POSITIONS[_choose(rng, [positions[b] for b in POSITIONS])]
                if position == "ST":  # the engine needs K, P or LS
                    position = list(specialists)[
                        _choose(rng, list(specialists.values()))]
                age = int(list(ages)[_choose(rng, list(ages.values()))])
                quantiles = model["share_quantiles"][capital_bucket(round_, number)]
                # Resampling real rookie seasons gives busts and late steals.
                impact = float(np.interp(
                    rng.random(), np.linspace(0, 1, len(quantiles)), quantiles))
                player = league.new_player(
                    position, impact, age, model["contract_years"])
                league.teams[code].roster.append(player)
                events.append(league.event(
                    "DRAFT", code,
                    f"{code} draft {player.name} (round {round_}, pick {overall})",
                    player_id=player.player_id, round=round_, pick=overall,
                    position=position))
        return events

"""Player box scores that always add up to the scoreboard.

The simulator decides the final score first. For each team this module then

1. splits the score into touchdowns with their conversions, field goals and the odd
   safety (``split_score``), so the points match exactly;
2. sets passing and rushing yards. The GRU's predicted box score only tilts them
   toward the pass or the run; it is not copied;
3. shares targets, carries, yards and touchdowns among the players who are healthy.
   A player's weight is his usage share (src/data/fit_usage_shares.py) times how
   well he plays this season (``season_value``, drawn from his impact bucket), times
   a random swing for the day. When a starter is out, the shares of those who are
   left grow to fill the gap.

It has its own random numbers, so turning it on never changes a result. All
touchdowns go to the offense: defensive and return scores, about 5% of real ones,
are not modelled.

    sim = SeasonSimulator(league, rng, ..., track_player_stats=True)
    sim.simulate_season()
    sim.stats.leaders("rush_yards", 5)
"""

import json
from pathlib import Path

import numpy as np

USAGE = (Path(__file__).resolve().parents[2] / "data" / "processed"
         / "player_usage_shares.json")
STATS = ("completions", "attempts", "pass_yards", "pass_td", "interceptions",
         "carries", "rush_yards", "rush_td", "targets", "receptions", "rec_yards",
         "rec_td", "two_pt", "fumbles_lost", "fg_made", "fg_att", "xp_made", "xp_att")
BALL_GROUPS = ("RB", "WR", "TE", "QB")
TILT_WEIGHT = 0.7  # how far the predicted pass/run balance is believed
YARDS_NOISE, BALANCE_NOISE = 0.08, 0.05
PRIOR_GAMES = 4  # games of a player's own shares worth as much as his depth-chart place
YEARLY_FADE = 0.6  # belief in real shares after each simulated season
QUALITY = 0.15  # effect on a player's share, and on his yards, per unit of value
FIELD_GOAL, SAFETY = 3, 2


def split_score(score, expected_touchdowns, rng, league=None) -> list:
    """Point values (8, 7, 6, 3, 2) of scoring plays that add up to ``score``.

    Every combination that fits is weighed by how common its parts are in real
    games, then one is drawn.
    """
    league = league or {"field_goals": 1.6, "safeties": 0.02, "extra_point": 0.87,
                        "two_points": 0.04}
    log = np.log
    plain = 1 - league["extra_point"] - league["two_points"]
    options, weights = [], []
    for touchdowns in range(score // 6 + 1):
        for safeties in range(3):
            for two in range(touchdowns + 1):
                rest = score - 6 * touchdowns - 2 * safeties - 2 * two
                for kicks in range(min(touchdowns - two, rest) + 1 if rest >= 0 else 0):
                    if (rest - kicks) % 3:
                        continue
                    goals = (rest - kicks) // 3
                    missed = touchdowns - two - kicks
                    weight = (
                        touchdowns * log(expected_touchdowns)
                        + goals * log(league["field_goals"]) - _log_factorial(goals)
                        + safeties * log(league["safeties"]) - _log_factorial(safeties)
                        + kicks * log(league["extra_point"]) - _log_factorial(kicks)
                        + two * log(league["two_points"]) - _log_factorial(two)
                        + missed * log(plain) - _log_factorial(missed))
                    options.append((two, kicks, missed, goals, safeties))
                    weights.append(weight)
    if not options:
        raise ValueError(f"no football scoring adds up to {score}")
    weights = np.exp(np.array(weights) - max(weights))
    two, kicks, missed, goals, safeties = options[
        rng.choice(len(options), p=weights / weights.sum())]
    return ([8] * two + [7] * kicks + [6] * missed + [FIELD_GOAL] * goals
            + [SAFETY] * safeties)


def _log_factorial(n):
    return float(np.log(np.arange(1, n + 1)).sum())


def _whole(values, total) -> np.ndarray:
    """Non-negative whole numbers in proportion to ``values`` that sum to ``total``."""
    values = np.asarray(values, float)
    if values.sum() <= 0:
        values = np.ones(len(values))
    exact = values * total / values.sum()
    out = np.floor(exact).astype(int)
    out[np.argsort(out - exact, kind="stable")[:total - out.sum()]] += 1
    return out


class StatAllocator:
    def __init__(self, usage: dict):
        self.usage = usage
        self.league = usage["league"]
        self.players = usage["players"]

    @classmethod
    def from_file(cls, path=USAGE):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path}: run src/data/fit_usage_shares.py first")
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    # -- who gets the ball ----------------------------------------------------

    def share(self, player, depth, kind, season, red_zone=False) -> float:
        """Expected share of the team's targets or carries.

        ``depth`` is the player's place (0 is first) among those healthy at his
        position. His own history counts for less as simulated years go by.
        """
        def pick(entry):
            return entry["red_zone_share"][kind] if red_zone else entry[f"{kind}_share"]
        places = self.usage["defaults"][player.group]
        typical = pick(places[depth]) if depth < len(places) else 0.0
        own = self.players.get(player.player_id)
        if own is None or own["group"] != player.group:
            return typical
        belief = (own["games"] / (own["games"] + PRIOR_GAMES)
                  * YEARLY_FADE ** max(season - own["last_season"] - 1, 0))
        return belief * pick(own) + (1 - belief) * typical

    @staticmethod
    def _first(team, *groups):
        """The best healthy player of the first of ``groups`` that has one."""
        fit = [p for p in team.roster if p.available]
        for group in (*groups, None):
            mine = [p for p in fit if group is None or p.group == group]
            if mine:
                return min(mine, key=lambda p: (-p.impact_rating, p.player_id))
        raise ValueError(f"{team.team} has nobody healthy")

    # -- one game -------------------------------------------------------------

    def allocate(self, game, league, predicted, rng) -> dict:
        """The box score of a finished game.

        ``predicted`` is the box the score model gave (``home_pass_yards`` and so
        on), or None. Returns ``home`` and ``away``, each with ``team``,
        ``safeties`` and ``players`` (player_id -> line), and ``scoring``: every
        scoring play in order, with ``t`` from 0 (kickoff) to 1 (final whistle).
        """
        box, scoring = {}, []
        for side, code, score in (("home", game.home_team, game.home_score),
                                  ("away", game.away_team, game.away_score)):
            hint = {k: predicted[f"{side}_{k}"] for k in (
                "pass_yards", "rush_yards", "pass_tds", "rush_tds", "turnovers")
                } if predicted else None
            box[side], plays = self._side(
                league.teams[code], score, hint, league.season, rng)
            scoring += [{"side": side, "team": code, **play} for play in plays]
        order = rng.permutation(len(scoring))
        times = np.sort(rng.uniform(0.03, 0.99, len(scoring)))
        box["scoring"] = [{**scoring[i], "t": round(float(t), 4)}
                          for i, t in zip(order, times)]
        return box

    def _side(self, team, score, hint, season, rng):
        fit = self.league
        hint = hint or {"pass_yards": fit["pass_yards"], "rush_yards": fit["rush_yards"],
                        "pass_tds": 0, "rush_tds": 0, "turnovers": rng.poisson(1.3)}
        expected = fit["touchdowns"]
        if hint["pass_tds"] + hint["rush_tds"]:
            expected = (expected + hint["pass_tds"] + hint["rush_tds"]) / 2
        plays = split_score(score, expected, rng, fit)
        touchdowns = [p for p in plays if p >= 6]

        # The predicted box as a game script: how much offense, how much of it passing.
        usual = fit["pass_yards"] / (fit["pass_yards"] + fit["rush_yards"])
        total = max(hint["pass_yards"] + hint["rush_yards"], 1)
        balance = np.clip(usual + TILT_WEIGHT * (hint["pass_yards"] / total - usual)
                          + BALANCE_NOISE * rng.standard_normal(), 0.2, 0.95)
        total = max(total * np.exp(YARDS_NOISE * rng.standard_normal()), 60)
        # Two usual touchdowns' worth of belief against the predicted ones.
        pass_share = (2 * fit["pass_td_share"] + hint["pass_tds"]) / (
            2 + hint["pass_tds"] + hint["rush_tds"])
        by_air = int(rng.binomial(len(touchdowns), pass_share))

        cast = self._cast(team, season)
        passer = self._first(team, "QB", "RB", "WR")
        kicker = self._first(team, "K", "P")
        lines = {}

        def line(player):
            return lines.setdefault(player.player_id, {
                "name": player.name, "group": player.group, "team": team.team,
                **dict.fromkeys(STATS, 0)})

        air = self._passing(cast, passer, int(round(total * balance)), by_air, line, rng)
        ground = self._rushing(cast, int(round(total * (1 - balance))),
                               len(touchdowns) - by_air, line, rng)
        self._turnovers(cast, passer, hint["turnovers"], line, rng)

        scored = air + ground
        scored = [scored[i] for i in rng.permutation(len(scored))]
        out, safeties = [], 0
        for points in plays:
            play = {"points": points}
            if points >= 6:
                play.update(kind="TD", **scored.pop())
                if points == 8:
                    by_pass = rng.random() < fit["two_point_pass_share"]
                    getter = self._weighted(cast, "target" if by_pass else "carry", rng)
                    line(getter)["two_pt"] += 1
                    play["two_pt"] = getter.player_id
                elif points == 7:
                    line(kicker)["xp_made"] += 1
                    line(kicker)["xp_att"] += 1
                elif rng.random() < 0.6:  # else a failed two-point try
                    line(kicker)["xp_att"] += 1
            elif points == FIELD_GOAL:
                line(kicker)["fg_made"] += 1
                line(kicker)["fg_att"] += 1
                play.update(kind="FG", scorer=kicker.player_id, passer=None, how="kick",
                            yards=self._quantile("field_goal_yards", rng))
            else:
                safeties += 1
                play.update(kind="SAFETY", scorer=None, passer=None, how="safety", yards=0)
            out.append(play)
        misses = fit["field_goals"] * (1 / fit["field_goal_rate"] - 1)
        line(kicker)["fg_att"] += int(rng.poisson(misses))
        return {"team": team.team, "safeties": safeties,
                "players": {k: v for k, v in lines.items() if any(v[s] for s in STATS)}
                }, out

    def _cast(self, team, season) -> dict:
        """The healthy ball carriers and their weights for each kind of play."""
        players, weights = [], {}
        for group in BALL_GROUPS:
            chart = sorted((p for p in team.roster if p.group == group and p.available),
                           key=lambda p: (-p.impact_rating, p.player_id))
            if group == "QB":
                chart = chart[:1]
            for depth, p in enumerate(chart):
                quality = np.exp(QUALITY * np.clip(p.season_value, -2.5, 2.5))
                players.append(p)
                for kind in ("target", "carry"):
                    for zone in (False, True):
                        # The passer does not throw to himself.
                        weights.setdefault((kind, zone), []).append(
                            0.0 if group == "QB" and kind == "target" else
                            quality * self.share(p, depth, kind, season, zone))
        if not players:  # nobody left at any of the four positions
            players = [self._first(team, "FB")]
            weights = {(kind, zone): [1.0] for kind in ("target", "carry")
                       for zone in (False, True)}
        weights = {key: np.array(value) for key, value in weights.items()}
        for key, value in weights.items():
            if not value.any():  # nobody left has ever done this
                weights[key] = np.ones(len(value))
        return {"players": players, **weights}

    @staticmethod
    def _weighted(cast, kind, rng):
        """One player, by his share inside the 20."""
        weights = cast[kind, True]
        return cast["players"][rng.choice(len(weights), p=weights / weights.sum())]

    def _quantile(self, name, rng) -> int:
        values = self.league[name]
        return int(np.interp(rng.random(), np.linspace(0, 1, len(values)), values))

    def _touches(self, cast, kind, count, rng) -> np.ndarray:
        """Today's targets or carries, uneven in the way real games are."""
        weights = cast[kind, False]
        steady = self.league[f"{kind}_concentration"]
        today = rng.dirichlet(np.maximum(steady * weights / weights.sum(), 1e-3))
        today[weights == 0] = 0.0
        return rng.multinomial(count, today / today.sum())

    def _yards(self, cast, touches, scorers, lengths, total, kind, rng):
        """Split a team's yards; everyone has at least his touchdowns' lengths."""
        shape, key = ((self.league["catch_shape"], "yards_per_catch") if kind == "target"
                      else (self.league["run_shape"], "yards_per_carry"))
        fixed = np.zeros(len(touches), int)
        np.add.at(fixed, scorers, lengths)
        quality = np.array([
            self.usage["positions"][p.group][key] * np.exp(QUALITY * np.clip(
                p.season_value, -2.5, 2.5)) if p.group in self.usage["positions"] else 1.0
            for p in cast["players"]])
        others = touches - np.bincount(scorers, minlength=len(touches))
        raw = rng.gamma(np.maximum(others * shape, 1e-9)) * quality / shape
        if not others.any():  # every touch was a touchdown
            raw = touches.astype(float)
        return fixed + _whole(raw, total - fixed.sum())

    def _lengths(self, name, count, room, rng) -> list:
        """Touchdown lengths that fit into the team's yards."""
        out = [self._quantile(name, rng) for _ in range(count)]
        while sum(out) > room:
            out[int(np.argmax(out))] //= 2
        return [max(1, n) for n in out]

    def _passing(self, cast, passer, yards, touchdowns, line, rng) -> list:
        fit = self.league
        a, c = fit["attempts"], fit["completions"]
        attempts = a["weights"] @ np.array([1, yards]) + a["sd"] * rng.standard_normal()
        attempts = int(np.clip(round(attempts), max(touchdowns, 8), 70))
        completions = (c["weights"] @ np.array([1, yards, attempts])
                       + c["sd"] * rng.standard_normal())
        completions = int(np.clip(round(completions), max(touchdowns, 3), attempts))
        yards = max(yards, completions, touchdowns)

        scorers = np.array([cast["players"].index(self._weighted(cast, "target", rng))
                            for _ in range(touchdowns)], int)
        targets = self._touches(cast, "target", max(
            completions, round(attempts * fit["targets_per_attempt"])), rng)
        needed = np.bincount(scorers, minlength=len(targets))
        targets = np.maximum(targets, needed)
        # Catches: his touchdowns, then the rest by targets left and sure hands.
        catches = needed.copy()
        rate = np.array([self.usage["positions"].get(p.group, {"catch_rate": 0.5})[
            "catch_rate"] for p in cast["players"]])
        chances = np.repeat(np.arange(len(targets)), targets - needed)
        order = np.argsort(-rate[chances] - rng.gumbel(0, 0.35, len(chances)))
        np.add.at(catches, chances[order[:completions - touchdowns]], 1)
        # More touchdown catches than thrown to him leave the count a little higher.
        attempts = max(attempts, int(targets.sum()))
        lengths = self._lengths("pass_td_yards", touchdowns, 0.8 * yards, rng)
        gained = self._yards(cast, catches, scorers, lengths, max(yards, sum(lengths)),
                             "target", rng)
        for p, thrown, caught, gain, scores in zip(
                cast["players"], targets, catches, gained, needed):
            if thrown:
                mine = line(p)
                mine["targets"] += int(thrown)
                mine["receptions"] += int(caught)
                mine["rec_yards"] += int(gain)
                mine["rec_td"] += int(scores)
        mine = line(passer)
        mine["attempts"] += attempts
        mine["completions"] += int(catches.sum())
        mine["pass_yards"] += int(gained.sum())
        mine["pass_td"] += touchdowns
        return [{"how": "pass", "scorer": cast["players"][i].player_id,
                 "passer": passer.player_id, "yards": n}
                for i, n in zip(scorers, lengths)]

    def _rushing(self, cast, yards, touchdowns, line, rng) -> list:
        c = self.league["carries"]
        carries = c["weights"] @ np.array([1, yards]) + c["sd"] * rng.standard_normal()
        carries = int(np.clip(round(carries), max(touchdowns, 8), 60))
        scorers = np.array([cast["players"].index(self._weighted(cast, "carry", rng))
                            for _ in range(touchdowns)], int)
        needed = np.bincount(scorers, minlength=len(cast["players"]))
        runs = np.maximum(self._touches(cast, "carry", carries, rng), needed)
        lengths = self._lengths("rush_td_yards", touchdowns, 0.8 * yards, rng)
        gained = self._yards(cast, runs, scorers, lengths, max(yards, sum(lengths)),
                             "carry", rng)
        for p, count, gain, scores in zip(cast["players"], runs, gained, needed):
            if count:
                mine = line(p)
                mine["carries"] += int(count)
                mine["rush_yards"] += int(gain)
                mine["rush_td"] += int(scores)
        return [{"how": "run", "scorer": cast["players"][i].player_id, "passer": None,
                 "yards": n} for i, n in zip(scorers, lengths)]

    def _turnovers(self, cast, passer, count, line, rng):
        thrown = line(passer)
        room = thrown["attempts"] - thrown["completions"]
        picks = min(int(rng.binomial(int(count), self.league["interception_share"])), room)
        thrown["interceptions"] += picks
        carried = [p for p in cast["players"]
                   if line(p)["carries"] + line(p)["receptions"] or p is passer]
        touches = np.array([line(p)["carries"] + line(p)["receptions"] + 8 * (p is passer)
                            for p in carried], float)
        for _ in range(int(count) - picks):
            loser = carried[rng.choice(len(carried), p=touches / touches.sum())]
            line(loser)["fumbles_lost"] += 1


def describe_touchdown(play, names) -> str:
    """'J. Chase 23 yd pass from J. Burrow'. ``names`` maps player_id to a name."""
    text = f"{names(play['scorer'])} {play['yards']} yd {play['how']}"
    return text + (f" from {names(play['passer'])}" if play["passer"] else "")


class SeasonStats:
    """Regular-season totals for every player, fed one box score at a time."""

    def __init__(self):
        self.lines = {}  # player_id -> totals; ``team`` is his latest

    def add(self, box):
        for side in ("home", "away"):
            for player_id, line in box[side]["players"].items():
                total = self.lines.setdefault(player_id, {
                    "player_id": player_id, "games": 0, **dict.fromkeys(STATS, 0)})
                total.update(name=line["name"], group=line["group"], team=line["team"])
                total["games"] += 1
                for stat in STATS:
                    total[stat] += line[stat]

    def leaders(self, stat, count=5) -> list:
        return sorted(self.lines.values(), key=lambda t: (-t[stat], t["player_id"]))[:count]

    @staticmethod
    def production(line) -> float:
        """One number for a season on offense, close to standard fantasy scoring."""
        return (0.04 * line["pass_yards"] + 4 * line["pass_td"]
                - 2 * (line["interceptions"] + line["fumbles_lost"])
                + 0.1 * (line["rush_yards"] + line["rec_yards"])
                + 6 * (line["rush_td"] + line["rec_td"]) + 2 * line["two_pt"])

    def mvp_race(self, standings, count=5) -> list:
        """The most productive players, with their teams' records counting as much.

        ``standings`` maps team to (wins, losses, ties, ...).
        """
        def value(line):
            wins, losses, ties = standings[line["team"]][:3]
            games = max(wins + losses + ties, 1)
            return self.production(line) * (wins + ties / 2) / games
        return sorted(self.lines.values(), key=lambda t: (-value(t), t["player_id"]))[:count]

    def mvp(self, standings) -> dict | None:
        return next(iter(self.mvp_race(standings, 1)), None)

    def opoy(self) -> dict | None:
        """The most productive running back, receiver or tight end."""
        return max((t for t in self.lines.values() if t["group"] != "QB"),
                   key=self.production, default=None)

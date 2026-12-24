"""The day-by-day season loop.

One calendar week runs Monday to Sunday. A Monday or Tuesday game belongs to the
previous NFL week, so ``Game.calendar_week`` says which loop plays it.
"""

from dataclasses import dataclass

from src.data.clean_and_engineer import (CARRYOVER_WEIGHT, EWMA_SPANS,
                                         FEATURE_NAMES as FEATURES)
from src.data.coach_h2h import PRIOR_GAMES, PRIOR_WINS
from src.sim.events_interface import EventEngine, StubEventEngine
from src.sim.models import ROSTER_MINIMUMS, ROSTER_SIZE, LeagueState
from src.sim.predictor import BaselineScorePredictor
from src.sim.schedule import (DAYS, generate_schedule, load_real_schedule,
                              playoff_games, playoff_seeds)
from src.sim.seeder import FREE_AGENT_POOL, set_strength_reference
from src.sim.stat_allocator import SeasonStats, StatAllocator, describe_touchdown

TRADE_DEADLINE_WEEK = 8
QUESTIONABLE_PLAYS = 0.75
RE_SIGN_CHANCE = 0.6
ROOKIE_SPOTS = 7  # left open in free agency for the draft class
REPLACEMENT_IMPACT, REPLACEMENT_AGE = 0.05, 23
# In the offseason a backup loses this much appeal for each year past the age, since
# teams fill the bottom of a roster with cheap young players. Set so that roster age
# and rookies per team match real Week 1 rosters of 2016-2023.
BACKUP_BELOW, BACKUP_AGE, YEARLY_COST = 0.6, 25, 0.12
FIRST_GAME_REST = 7  # days, as nflverse records a season opener
ROLE_WEIGHT = 0.5  # how far a new season's depth chart moves a player's impact
# offence stat -> the opponent's defensive stat it becomes
MIRRORED = {"off_epa_per_play": "def_epa_per_play",
            "off_success_rate": "def_success_rate",
            "pass_epa_per_play": "def_pass_epa_per_play",
            "rush_epa_per_play": "def_rush_epa_per_play",
            "turnovers_committed": "turnovers_forced"}


@dataclass
class SeasonResult:
    season: int
    champion: str
    standings: dict  # team -> (wins, losses, ties, points for, points against)
    games: list


class SeasonSimulator:
    def __init__(self, league: LeagueState, rng, events=None, predictor=None,
                 development=None, track_player_stats: bool = False):
        """``rng`` is a ``np.random.Generator``; it is the only randomness.

        ``development`` is a ``PlayerDevelopment``. Without one, players keep the
        value they came with.

        ``track_player_stats`` gives every game a box score (``Game.box``), logs
        touchdowns and keeps season totals in ``stats``. Results stay the same.
        """
        self.league = league
        self.rng = rng
        self.events = StubEventEngine() if events is None else events
        if not isinstance(self.events, EventEngine):
            raise TypeError("events must be an EventEngine")
        self.predictor = predictor or BaselineScorePredictor()
        self.development = development
        self._drawn = None  # the season the players' buckets were drawn for
        self._role_shares = self._depth_profile()
        self.stats = None  # SeasonStats of the season being played
        self._allocator = StatAllocator.from_file() if track_player_stats else None
        # A stream of its own, taken without using up any of ``rng``.
        self._stats_rng = rng.spawn(1)[0] if track_player_stats else None

    def _depth_profile(self):
        """group -> mean impact of the 1st, 2nd, ... player on a depth chart."""
        profile = {}
        for group in ROSTER_MINIMUMS:
            charts = [sorted((p for p in t.roster if p.group == group),
                             key=lambda p: -p.impact_rating) for t in self._teams()]
            profile[group] = []
            for rank in range(max(map(len, charts))):
                values = [c[rank].impact_rating for c in charts if rank < len(c)]
                profile[group].append(sum(values) / len(values))
        return profile

    @staticmethod
    def _depth_chart(team, group):
        return sorted((p for p in team.roster if p.group == group),
                      key=lambda p: (-p.appeal, p.player_id))

    def _log(self, events):
        self.league.event_log.extend(events)

    def _teams(self):
        return [self.league.teams[c] for c in sorted(self.league.teams)]

    # -- the season -----------------------------------------------------------

    def simulate(self, seasons: int) -> list:
        """Play ``seasons`` seasons, each followed by its offseason."""
        results = []
        for _ in range(seasons):
            results.append(self.simulate_season())
            self.run_offseason()
        return results

    def simulate_season(self) -> SeasonResult:
        """Regular season and playoffs. Standings stay until the offseason."""
        league = self.league
        if not league.schedule:
            league.schedule = self._schedule(league.season)
        if any(g.home_score is not None for g in league.schedule):
            raise RuntimeError("season already played: call run_offseason() first")
        set_strength_reference(league)
        self._draw_buckets()
        self.predictor.start_season(league, self.rng)
        if self._allocator:
            self.stats = SeasonStats()
        regular = list(league.schedule)
        calendar_week = max(g.calendar_week for g in regular)
        for week in range(1, calendar_week + 1):
            self.run_week(week, regular)

        standings = {
            t.team: (t.wins, t.losses, t.ties, t.points_for, t.points_against)
            for t in self._teams()}
        alive = {conference: playoff_seeds(league, conference, self.rng)
                 for conference in ("AFC", "NFC")}
        week = max(g.week for g in regular)
        champion = None
        while champion is None:
            week += 1
            calendar_week += 1
            games = playoff_games(league.season, week, alive)
            for game in games:
                game.calendar_week = calendar_week
            league.schedule.extend(games)
            self.run_week(calendar_week, games, playoffs=True)
            winners = {g.home_team if g.home_score > g.away_score else g.away_team
                       for g in games}
            losers = {t for g in games
                      for t in (g.home_team, g.away_team) if t not in winners}
            alive = {c: [t for t in seeds if t not in losers]
                     for c, seeds in alive.items()}
            if games[0].context.get("is_super_bowl"):
                champion = next(iter(winners))
        return SeasonResult(league.season, champion, standings,
                            list(league.schedule))

    def _draw_buckets(self):
        if self.development and self._drawn != self.league.season:
            self.development.start_season(self.league, self.rng)
            self._drawn = self.league.season

    def _trade(self, events):
        """Log trades; the players start over with their new teams."""
        self._log(events)
        if self.development and self._drawn == self.league.season:
            moved = {i for e in events for i in e.payload.get("player_ids", ())}
            self.development.after_trade(
                [p for t in self._teams() for p in t.roster if p.player_id in moved],
                self.rng)

    def run_week(self, calendar_week: int, games: list, playoffs=False):
        """Monday to Sunday, playing whichever of ``games`` fall in this week."""
        league, rng = self.league, self.rng
        this_week = [g for g in games if g.calendar_week == calendar_week]
        for day in DAYS:
            league.week, league.day = calendar_week, day
            league.day_index += 1
            today = [g for g in this_week if g.day == day]
            playing = {t for g in today for t in (g.home_team, g.away_team)}

            if day == "Tue":
                self._log(self.events.roll_retirements(league, False, rng))
                self._fill_rosters()
                if calendar_week <= TRADE_DEADLINE_WEEK and not playoffs:
                    self._trade(self.events.roll_trades(league, calendar_week, rng))
            elif day == "Wed":
                self._practice(sorted(set(league.teams) - playing))
            elif day == "Thu":
                self._settle_questionable(sorted(playing))
                self._practice(sorted(set(league.teams) - playing))
            elif day == "Fri":
                self._settle_questionable(sorted(league.teams))
            elif day == "Sat":
                self._fill_rosters()

            self._play(today)
            # After the Monday night game, so a player ruled out for that game
            # cannot heal just before it.
            if day == "Mon":
                self._recover()

    # -- daily steps ----------------------------------------------------------

    def _recover(self):
        for team in self._teams():
            for player in team.roster:
                if player.injury_status not in ("Out", "IR"):
                    continue
                # The Monday right after a game injury is not a week missed yet.
                if (player.injured_in_game
                        and self.league.day_index - player.injury_day < 7):
                    continue
                player.injury_weeks_left -= 1
                if player.injury_weeks_left <= 0:
                    self._heal(team.team, player)

    def _heal(self, team, player):
        player.injury_status, player.injury_weeks_left = "Healthy", 0
        self._log([self.league.event(
            "RECOVERY", team, f"{player.name} ({player.position}) returns",
            player_id=player.player_id)])

    def _practice(self, teams):
        self.league.activity = "practice"
        self._log(self.events.roll_injuries(
            self.league, self.league.day, teams, self.rng))

    def _settle_questionable(self, teams):
        self.league.activity = "practice"
        for code in teams:
            for player in self.league.teams[code].roster:
                if player.injury_status != "Questionable":
                    continue
                if self.rng.random() < QUESTIONABLE_PLAYS:
                    self._heal(code, player)
                else:
                    self._log([self.league.injure(code, player, 1)])

    def _play(self, games):
        if not games:
            return
        league = self.league
        calendar_week = league.week
        playing = []
        for game in games:
            league.week = game.week
            self._play_game(game)
            playing += [game.home_team, game.away_team]
        league.activity = "game"
        self._log(self.events.roll_injuries(
            league, league.day, sorted(playing), self.rng))
        league.activity = "practice"
        league.week = calendar_week

    def _play_game(self, game):
        league = self.league
        home, away = league.teams[game.home_team], league.teams[game.away_team]
        game.context = self._context(game, home, away)
        predicted = None  # the model's box score, if it has one
        if self._allocator and hasattr(self.predictor, "predict_game_with_box"):
            home_score, away_score, predicted = self.predictor.predict_game_with_box(
                home, away, game.context, self.rng)
        else:
            home_score, away_score = self.predictor.predict_game(
                home, away, game.context, self.rng)
        home_score, away_score = int(home_score), int(away_score)
        if game.is_playoff and home_score == away_score:  # whatever the model says
            if self.rng.random() < 0.5:
                home_score += 3
            else:
                away_score += 3
        game.home_score, game.away_score = home_score, away_score
        self.predictor.record_result(
            home, away, game.context, home_score, away_score)

        for team, scored, allowed in ((home, home_score, away_score),
                                      (away, away_score, home_score)):
            if not game.is_playoff:
                team.points_for += scored
                team.points_against += allowed
                team.wins += scored > allowed
                team.losses += scored < allowed
                team.ties += scored == allowed
            self._update_stats(team, scored, allowed)
            team.record_snaps()
            team.stat_state["last_day"] = league.day_index
        self._record_meeting(home.head_coach, away.head_coach,
                             home_score, away_score)

        payload = dict(game_id=game.game_id, home_team=game.home_team,
                       away_team=game.away_team, home_score=home_score,
                       away_score=away_score, is_playoff=game.is_playoff)
        if game.context.get("is_super_bowl"):
            payload["champion"] = (home if home_score > away_score else away).team
        self._log([league.event(
            "GAME", game.home_team,
            f"{game.away_team} {away_score} at {game.home_team} {home_score}",
            **payload)])
        if self._allocator:
            self._box_score(game, predicted)

    def _box_score(self, game, predicted):
        """Hand the final score out to the players who were fit to play."""
        league = self.league
        game.box = self._allocator.allocate(game, league, predicted, self._stats_rng)
        if not game.is_playoff:
            self.stats.add(game.box)
        names = {i: line["name"] for side in ("home", "away")
                 for i, line in game.box[side]["players"].items()}
        self._log([league.event(
            "TOUCHDOWN", play["team"], describe_touchdown(play, names.get),
            game_id=game.game_id, player_id=play["scorer"], passer_id=play["passer"],
            how=play["how"], yards=play["yards"], points=play["points"], t=play["t"])
            for play in game.box["scoring"] if play["kind"] == "TD"])

    def _context(self, game, home, away):
        context = dict(game.context, week=game.week, is_playoff=game.is_playoff)
        neutral = context.get("is_neutral", False)
        context["is_dome"] = home.is_dome and not neutral
        if context["is_dome"]:
            context["temp"], context["wind"] = 70.0, 0.0
        else:
            month = (9 if game.week <= 4 else 10 if game.week <= 8 else
                     11 if game.week <= 13 else 12 if game.week <= 17 else 1)
            context["temp"], context["wind"] = home.climate.get(month, (55.0, 8.0))
        record = self.league.h2h.get(frozenset((home.head_coach, away.head_coach)))
        wins = games = 0.0
        if record and home.head_coach != away.head_coach:
            wins = record["wins"].get(home.head_coach, 0) + 0.5 * record["ties"]
            games = record["games"]
        context["h2h_shrunk_rate"] = (wins + PRIOR_WINS) / (games + PRIOR_GAMES)
        for side, team in (("home", home), ("away", away)):
            last = team.stat_state.get("last_day")
            context[f"{side}_rest"] = (
                FIRST_GAME_REST if last is None else self.league.day_index - last)
        return context

    def _record_meeting(self, home, away, home_score, away_score):
        if home == away:
            return
        record = self.league.h2h.setdefault(
            frozenset((home, away)), {"games": 0, "ties": 0, "wins": {}})
        record["games"] += 1
        if home_score == away_score:
            record["ties"] += 1
        else:
            winner = home if home_score > away_score else away
            record["wins"][winner] = record["wins"].get(winner, 0) + 1

    def _game_stats(self, scored, allowed):
        """Phase 1 per-game stats, estimated from the score alone."""
        stats = dict.fromkeys(FEATURES, 0.0)
        stats["points_scored"], stats["points_allowed"] = scored, allowed
        for name, (slope, intercept) in self.league.stat_model.items():
            floor = 0.0 if name == "turnovers_committed" else float("-inf")
            stats[name] = max(floor, slope * scored + intercept)
            if name in MIRRORED:
                stats[MIRRORED[name]] = max(floor, slope * allowed + intercept)
        return stats

    def _update_stats(self, team, scored, allowed):
        """Same expanding mean and pandas-style EWMA as the Phase 1 features."""
        state = team.stat_state
        games = state.get("games", 0) + 1
        state["games"] = games
        for name, value in self._game_stats(scored, allowed).items():
            feature = FEATURES[name]
            total = state.get(feature, 0.0) + value
            state[feature] = total
            team.rolling_stats[feature] = total / games
            for span in EWMA_SPANS:
                decay = 1 - 2 / (span + 1)
                top, bottom = state.get((feature, span), (0.0, 0.0))
                top, bottom = value + decay * top, 1 + decay * bottom
                state[feature, span] = (top, bottom)
                team.rolling_stats[f"{feature}_ewm{span}"] = top / bottom
        team.rolling_stats["games_played"] = games

    # -- rosters --------------------------------------------------------------

    @staticmethod
    def _offseason_worth(player):
        """``appeal``, less what an aging backup costs against a young one."""
        if player.impact_rating >= BACKUP_BELOW:
            return player.appeal
        return player.appeal - YEARLY_COST * max(player.age - BACKUP_AGE, 0)

    def _sign_one(self, team, group, kind, years=1):
        """Sign the best free agent (of ``group`` if given), else a replacement."""
        pool = [p for p in self.league.free_agents
                if p.available and (group is None or p.group == group)]
        if pool:
            player = max(pool, key=self._offseason_worth if kind == "free_agent"
                         else lambda p: p.appeal)
        else:
            player = self.league.new_player(
                group or "DB", REPLACEMENT_IMPACT, REPLACEMENT_AGE)
        self._log([self.league.sign(team.team, player, years, kind)])
        return player

    def _cut_one(self, team, keep=None, worth=lambda p: p.appeal):
        """Release the weakest player whose group can spare him."""
        available = [p for p in team.roster if p.available]
        counts, healthy = {}, {}
        for p in team.roster:
            counts[p.group] = counts.get(p.group, 0) + 1
        for p in available:
            healthy[p.group] = healthy.get(p.group, 0) + 1
        spare = [p for p in available if p is not keep
                 and counts[p.group] > ROSTER_MINIMUMS.get(p.group, 0)
                 and healthy[p.group] > 1]
        if not spare:
            return False
        self._log([self.league.release(
            team.team, min(spare, key=worth))])
        return True

    def _fill_rosters(self, kind="depth"):
        """Every position has someone healthy and every team has 53."""
        for team in self._teams():
            for group, minimum in ROSTER_MINIMUMS.items():
                members = [p for p in team.roster if p.group == group]
                short = max(minimum - len(members), 0)
                if not short and not any(p.available for p in members):
                    short = 1
                for _ in range(short):
                    signed = self._sign_one(team, group, kind)
                    if len(team.roster) > ROSTER_SIZE:
                        self._cut_one(team, keep=signed)
            while len(team.roster) < ROSTER_SIZE:
                self._sign_one(team, None, kind)

    # -- offseason ------------------------------------------------------------

    def run_offseason(self):
        league, rng = self.league, self.rng
        league.week, league.day, league.activity = 0, "Mon", "practice"
        if self.development:
            self.development.end_season(league)
        self._log(self.events.roll_staff_changes(league, rng))
        self._age_players()
        self._log(self.events.roll_retirements(league, True, rng))
        self._re_sign()
        self._offseason_trades()
        self._free_agency()
        self._log(self.events.run_rookie_draft(league, rng))
        self._finalize_rosters()
        self._reset_teams()
        league.season += 1
        set_strength_reference(league)
        league.schedule = self._schedule(league.season)

    def _offseason_trades(self):
        events = self.events.roll_offseason_trades(self.league, self.rng)
        self._log(events)
        moved = {i for e in events for i in e.payload.get("player_ids", ())}
        for team in self._teams():
            for player in team.roster:
                player.traded = player.player_id in moved

    def _schedule(self, season):
        return load_real_schedule(season) or generate_schedule(season, self.rng)

    def _age_players(self):
        rostered = [p for t in self._teams() for p in t.roster]
        for player in rostered + self.league.free_agents:
            player.age += 1
            player.years_exp += 1
            player.contract_years_left = max(player.contract_years_left - 1, 0)
            player.injury_status, player.injury_weeks_left = "Healthy", 0
            player.snap_total, player.snap_games = 0.0, 0
            # Without this, rookies never turn into starters over long runs.
            if player.years_exp <= 2 and player.age <= 25:
                player.impact_rating = round(min(0.95, player.impact_rating + 0.08), 3)
            elif player.age >= 31:
                player.impact_rating = round(max(0.02, player.impact_rating - 0.05), 3)

    def _re_sign(self):
        for team in self._teams():
            for player in [p for p in team.roster if p.contract_years_left <= 0]:
                if self.rng.random() < RE_SIGN_CHANCE:
                    self._log([self.league.sign(
                        team.team, player, self.rng.integers(1, 5), "re_sign")])
                else:
                    self._log([self.league.release(team.team, player)])

    def _free_agency(self):
        """Worst team first: fill position minimums, then up to the rookie room."""
        order = sorted(self._teams(), key=lambda t: (
            t.win_pct, t.points_for - t.points_against, t.team))
        for team in order:
            for group, minimum in ROSTER_MINIMUMS.items():
                for _ in range(minimum - sum(p.group == group for p in team.roster)):
                    self._sign_one(team, group, "free_agent",
                                   self.rng.integers(1, 4))
            while len(team.roster) < ROSTER_SIZE - ROOKIE_SPOTS:
                self._sign_one(team, None, "free_agent", self.rng.integers(1, 4))

    def _finalize_rosters(self):
        for team in self._teams():
            while len(team.roster) > ROSTER_SIZE and self._cut_one(
                    team, worth=self._offseason_worth):
                pass
        self._fill_rosters(kind="free_agent")
        self._assign_roles()
        self.league.free_agents = sorted(
            self.league.free_agents,
            key=lambda p: (-p.appeal, p.player_id))[:FREE_AGENT_POOL]

    def _assign_roles(self):
        """Whoever tops the depth chart gets a starter's share of the snaps."""
        for team in self._teams():
            for group, shares in self._role_shares.items():
                chart = self._depth_chart(team, group)
                for player, share in zip(chart, shares):
                    player.impact_rating = round(
                        (1 - ROLE_WEIGHT) * player.impact_rating
                        + ROLE_WEIGHT * share, 3)

    def _reset_teams(self):
        """Carry half of last season into next year's preseason figures."""
        teams = self._teams()
        played = sum(t.stat_state.get("games", 0) for t in teams)
        for team in teams:
            games = team.stat_state.get("games", 0)
            if games:
                carried = {"games_played": 0}
                for feature in FEATURES.values():
                    mean = sum(t.stat_state.get(feature, 0.0)
                               for t in teams) / played
                    for suffix in ("", *(f"_ewm{s}" for s in EWMA_SPANS)):
                        carried[feature + suffix] = (
                            CARRYOVER_WEIGHT * team.rolling_stats[feature + suffix]
                            + (1 - CARRYOVER_WEIGHT) * mean)
                team.preseason_stats = carried
        for team in teams:
            if team.stat_state:
                team.rolling_stats = dict(team.preseason_stats)
                team.stat_state = {}
            team.prior_win_pct = team.win_pct
            team.wins = team.losses = team.ties = 0
            team.points_for = team.points_against = 0

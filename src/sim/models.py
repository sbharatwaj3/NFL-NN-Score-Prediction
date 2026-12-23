"""Core state for the season simulator. Plain Python, no I/O.

Change rosters and injuries through the ``LeagueState`` methods rather than by
editing fields: they keep the bookkeeping the engine relies on and return the
matching ``SimEvent``. They do NOT append to ``event_log``; the engine does.
"""

from dataclasses import asdict, dataclass, field

# team -> (conference, division), current franchise codes.
DIVISIONS = {
    team: (conference, division)
    for conference, division, teams in [
        ("AFC", "East", "BUF MIA NE NYJ"), ("AFC", "North", "BAL CIN CLE PIT"),
        ("AFC", "South", "HOU IND JAX TEN"), ("AFC", "West", "DEN KC LAC LV"),
        ("NFC", "East", "DAL NYG PHI WAS"), ("NFC", "North", "CHI DET GB MIN"),
        ("NFC", "South", "ATL CAR NO TB"), ("NFC", "West", "ARI LA SEA SF"),
    ]
    for team in teams.split()
}

ROSTER_SIZE = 53
POSITION_GROUPS = {
    "CB": "DB", "FS": "DB", "SS": "DB", "S": "DB", "SAF": "DB",
    "T": "OL", "G": "OL", "C": "OL", "OT": "OL", "OG": "OL",
    "DE": "DL", "DT": "DL", "NT": "DL",
    "ILB": "LB", "OLB": "LB", "MLB": "LB",
    "FB": "RB", "HB": "RB",
}
# Fewest players of each group a 53-man roster may carry.
ROSTER_MINIMUMS = {"QB": 2, "RB": 3, "WR": 5, "TE": 3, "OL": 8, "DL": 7,
                   "LB": 5, "DB": 9, "K": 1, "P": 1, "LS": 1}
# side -> {group: (starter slots, weight of each slot)}
STARTERS = {
    "offense": {"QB": (1, 5.0), "RB": (1, 0.8), "WR": (3, 1.0), "TE": (1, 0.8),
                "OL": (5, 1.0), "K": (1, 0.5)},
    "defense": {"DL": (4, 1.0), "LB": (3, 0.8), "DB": (5, 0.9)},
}
IMPACT_PRIOR_GAMES = 4  # weight of the preseason rating against this season's snaps
INJURY_STATUSES = ("Healthy", "Questionable", "Out", "IR")
IR_WEEKS = 8  # injuries at least this long go on injured reserve


@dataclass
class Player:
    player_id: str
    name: str
    position: str
    age: int
    impact_rating: float  # 0-1, roughly the share of snaps a player takes
    contract_years_left: int
    injury_status: str = "Healthy"
    injury_weeks_left: int = 0
    years_exp: int = 0
    injury_day: int = 0
    injured_in_game: bool = False
    snap_total: float = 0.0  # snap shares added up over this season's games
    snap_games: int = 0

    @property
    def group(self) -> str:
        return POSITION_GROUPS.get(self.position, self.position)

    @property
    def current_rating(self) -> float:
        """Impact updated with this season's snaps, as in roster_strength.py."""
        return ((IMPACT_PRIOR_GAMES * self.impact_rating + self.snap_total)
                / (IMPACT_PRIOR_GAMES + self.snap_games))

    @property
    def available(self) -> bool:
        return self.injury_status in ("Healthy", "Questionable")


def starter_value(players, side: str) -> float:
    """Weighted impact of the best starting lineup these players can field."""
    total = 0.0
    for group, (slots, weight) in STARTERS[side].items():
        best = sorted((p.impact_rating for p in players if p.group == group),
                      reverse=True)[:slots]
        total += weight * sum(best)
    return total


def lineup_missing(players, side: str) -> float:
    """Share of the best lineup's value lost to unavailable players, 0 to 1.

    ``players`` holds (group, impact, available). Quarterbacks are left out: they
    have their own features. The training data and the simulator both use this.
    """
    full = active = 0.0
    for group, (slots, weight) in STARTERS[side].items():
        if group == "QB":
            continue
        ranked = sorted(((impact, bool(available)) for g, impact, available
                         in players if g == group), reverse=True)
        full += weight * sum(impact for impact, _ in ranked[:slots])
        active += weight * sum(
            [impact for impact, available in ranked if available][:slots])
    return 1.0 - active / full if full else 0.0


@dataclass
class Team:
    team: str
    conference: str
    division: str
    roster: list = field(default_factory=list)
    head_coach: str = "Unknown"
    gm_tier: int = 2
    owner_tier: int = 2
    wins: int = 0
    losses: int = 0
    ties: int = 0
    points_for: int = 0
    points_against: int = 0
    # Same names as the Phase 1 ``home_``/``away_`` features, without prefix.
    rolling_stats: dict = field(default_factory=dict)
    preseason_stats: dict = field(default_factory=dict)
    stat_state: dict = field(default_factory=dict)  # engine's running totals
    strength_reference: dict | None = None  # value that counts as 1.0
    is_dome: bool = False
    climate: dict = field(default_factory=dict)  # month -> (temp, wind)
    history: list = field(default_factory=list)  # recent games, for the GRU

    @property
    def win_pct(self) -> float:
        games = self.wins + self.losses + self.ties
        return (self.wins + 0.5 * self.ties) / games if games else 0.0

    def lineup_missing(self, side: str) -> float:
        """``lineup_missing`` for this roster as it stands now."""
        return lineup_missing(
            [(p.group, p.current_rating, p.available) for p in self.roster], side)

    def record_snaps(self):
        """Give out one game's snaps: the healthy move up the depth chart.

        The roles are the ones the full roster would fill, so with everyone
        healthy each player's rating stays where it is.
        """
        charts = {}
        for player in sorted(self.roster,
                             key=lambda p: (-p.impact_rating, p.player_id)):
            charts.setdefault(player.group, []).append(player)
        for chart in charts.values():
            healthy = [p for p in chart if p.available]
            for player, role in zip(healthy, chart):
                player.snap_total += role.impact_rating
                player.snap_games += 1

    def get_active_strength(self) -> dict:
        """Offense and defense of the best available lineup, 1.0 = reference."""
        healthy = [p for p in self.roster if p.available]
        strength = {}
        for side in STARTERS:
            reference = (self.strength_reference or {}).get(side)
            if reference is None:
                reference = starter_value(self.roster, side)
            strength[side] = (starter_value(healthy, side) / reference
                              if reference else 1.0)
        return strength


@dataclass
class Game:
    game_id: str
    season: int
    week: int  # NFL week, as in nflverse (playoffs continue the count)
    day: str  # "Mon" ... "Sun"
    home_team: str
    away_team: str
    is_playoff: bool = False
    home_score: int | None = None
    away_score: int | None = None
    context: dict = field(default_factory=dict)
    calendar_week: int = 0  # Mon-Sun week the game is played in

    def __post_init__(self):
        # A Monday or Tuesday game is played after its week's Sunday.
        if not self.calendar_week:
            self.calendar_week = self.week + (self.day in ("Mon", "Tue"))


@dataclass
class SimEvent:
    season: int
    week: int
    day: str
    event_type: str  # INJURY RECOVERY TRADE RETIREMENT DRAFT GAME SIGNING
    team: str | None
    description: str
    payload: dict = field(default_factory=dict)  # JSON-serialisable values only

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LeagueState:
    season: int
    teams: dict
    week: int = 1
    day: str = "Mon"
    free_agents: list = field(default_factory=list)
    schedule: list = field(default_factory=list)
    event_log: list = field(default_factory=list)
    day_index: int = 0  # days simulated, used to time injuries
    activity: str = "practice"  # or "game": what roll_injuries is rolling for
    h2h: dict = field(default_factory=dict)  # coach pair -> record
    stat_model: dict = field(default_factory=dict)  # stat -> (slope, intercept)
    next_player_number: int = 0

    def event(self, event_type, team, description, **payload) -> SimEvent:
        """A SimEvent stamped with the current date."""
        return SimEvent(self.season, self.week, self.day, event_type, team,
                        description, payload)

    def new_player(self, position, impact, age, contract_years=1) -> Player:
        """A generated player (not yet on any roster)."""
        self.next_player_number += 1
        player_id = f"SIM-{self.season}-{self.next_player_number}"
        return Player(player_id, f"{position} {player_id}", position, int(age),
                      round(float(impact), 3), int(contract_years))

    def injure(self, team, player, weeks) -> SimEvent:
        """Injure for ``weeks`` missed weeks; 0 means Questionable this week."""
        weeks = int(weeks)
        player.injury_weeks_left = weeks
        player.injury_status = ("Questionable" if weeks == 0
                                else "IR" if weeks >= IR_WEEKS else "Out")
        player.injury_day = self.day_index
        player.injured_in_game = self.activity == "game"
        return self.event(
            "INJURY", team, f"{player.name} ({player.position}) is "
            f"{player.injury_status}", player_id=player.player_id, weeks=weeks,
            status=player.injury_status, in_game=player.injured_in_game)

    def retire(self, team, player) -> SimEvent:
        """Remove a player for good. ``team`` is None for a free agent."""
        pool = self.teams[team].roster if team else self.free_agents
        pool.remove(player)
        return self.event(
            "RETIREMENT", team, f"{player.name} ({player.position}) retires",
            player_id=player.player_id, age=player.age)

    def sign(self, team, player, years, kind) -> SimEvent:
        """Sign a player (from free agency, or a new deal with his own team)."""
        if player in self.free_agents:
            self.free_agents.remove(player)
        roster = self.teams[team].roster
        if player not in roster:
            roster.append(player)
        player.contract_years_left = int(years)
        return self.event(
            "SIGNING", team, f"{team} sign {player.name} ({player.position})",
            player_id=player.player_id, years=int(years), kind=kind)

    def release(self, team, player) -> SimEvent:
        self.teams[team].roster.remove(player)
        player.contract_years_left = 0
        self.free_agents.append(player)
        return self.event(
            "SIGNING", team, f"{team} release {player.name} ({player.position})",
            player_id=player.player_id, years=0, kind="release")

    def trade(self, team_a, player_a, team_b, player_b) -> SimEvent:
        """Swap one player each way; roster sizes are unchanged."""
        roster_a, roster_b = self.teams[team_a].roster, self.teams[team_b].roster
        roster_a.remove(player_a)
        roster_b.remove(player_b)
        roster_a.append(player_b)
        roster_b.append(player_a)
        return self.event(
            "TRADE", team_a,
            f"{team_a} send {player_a.name} to {team_b} for {player_b.name}",
            teams=[team_a, team_b],
            player_ids=[player_a.player_id, player_b.player_id])

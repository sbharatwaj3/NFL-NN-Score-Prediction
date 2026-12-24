"""Regular-season schedules (real or generated) and the playoff bracket."""

from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.data.constants import TEAM_MAP
from src.sim.models import DIVISIONS, Game

SCHEDULES = Path(__file__).resolve().parents[2] / "data" / "raw" / "schedules.parquet"
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
BYE_WEEKS = range(5, 15)
MAX_GAMES_OFF_PER_WEEK = 3  # at most six teams on a bye together


def _sorted(games):
    return sorted(games, key=lambda g: (g.calendar_week, DAYS.index(g.day), g.game_id))


def _game(season, week, day, home, away, **extra):
    return Game(f"{season}_{week:02d}_{away}_{home}", season, week, day,
                home, away, **extra)


@lru_cache(maxsize=4)
def _schedule_table(path, modified):
    """``modified`` is the file's timestamp, so a new download is read again."""
    return pd.read_parquet(path, columns=[
        "game_id", "season", "game_type", "week", "gameday", "weekday",
        "home_team", "away_team", "location"])


def load_real_schedule(season, path=SCHEDULES) -> list:
    """The actual regular-season matchups and days, without results.

    Returns [] for a season the file does not cover.
    """
    if not Path(path).exists():
        return []
    frame = _schedule_table(path, Path(path).stat().st_mtime_ns)
    frame = frame[(frame["season"] == season) & (frame["game_type"] == "REG")]
    if frame.empty:
        return []
    dates = [date.fromisoformat(d) for d in frame["gameday"]]
    mondays = [d - timedelta(days=d.weekday()) for d in dates]
    first = min(mondays)
    return _sorted(
        Game(row.game_id, season, int(row.week), row.weekday[:3],
             TEAM_MAP.get(row.home_team, row.home_team),
             TEAM_MAP.get(row.away_team, row.away_team),
             context={"is_neutral": row.location == "Neutral"},
             calendar_week=(monday - first).days // 7 + 1)
        for row, monday in zip(frame.itertuples(index=False), mondays))


def _divisions():
    """conference -> [East, North, South, West] lists of team codes."""
    grouped = {}
    for team in sorted(DIVISIONS):
        grouped.setdefault(DIVISIONS[team], []).append(team)
    return {conf: [grouped[c, d] for c, d in sorted(grouped) if c == conf]
            for conf in ("AFC", "NFC")}


def _rounds(season):
    """17 rounds in which every team plays once: (divisional, other) rounds."""
    divisions = _divisions()
    halves = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]

    divisional = []
    for first_leg in (True, False):
        for matching in halves:
            games = []
            for conf in divisions.values():
                for division in conf:
                    for a, b in matching:
                        pair = (division[a], division[b])
                        games.append(pair if first_leg else pair[::-1])
            divisional.append(games)

    def same_conference(pairing, shift):
        return [(conf[a][i], conf[b][(i + shift) % 4])
                for conf in divisions.values() for a, b in pairing
                for i in range(4)]

    def cross_conference(offset, shift):
        return [(divisions["AFC"][d][i],
                 divisions["NFC"][(d + offset) % 4][(i + shift) % 4])
                for d in range(4) for i in range(4)]

    # Which divisions meet rotates with the season.
    other = [same_conference(halves[season % 3], k) for k in range(4)]
    other += [cross_conference(season % 4, k) for k in range(4)]
    other += [same_conference(halves[(season + 1) % 3], k) for k in range(2)]
    other.append(cross_conference((season + 1) % 4, 0))
    return divisional, other


def _balance_home_games(rounds):
    """Pick hosts for non-divisional games so each team has 5 or 6 of them.

    Walk an Euler circuit and let each team host the game it leaves by. One
    dummy game per team makes every team's game count even.
    """
    teams = sorted(DIVISIONS)
    edges = [pair for games in rounds for pair in games]
    real = len(edges)
    edges += [(teams[i], teams[i + 1]) for i in range(0, len(teams), 2)]
    incident = {t: [] for t in teams}
    for index, (a, b) in enumerate(edges):
        incident[a].append(index)
        incident[b].append(index)

    host, used = {}, [False] * len(edges)
    for start in teams:
        stack = [start]
        while stack:
            team = stack[-1]
            while incident[team] and used[incident[team][-1]]:
                incident[team].pop()
            if not incident[team]:
                stack.pop()
                continue
            index = incident[team].pop()
            used[index] = True
            a, b = edges[index]
            opponent = b if team == a else a
            host[index] = (team, opponent)
            stack.append(opponent)

    oriented = iter(host[i] for i in range(real))
    return [[next(oriented) for _ in games] for games in rounds]


def _pick_bye_games(weeks, rng):
    """One game per team, from weeks 5-14, to move to week 18 (its bye)."""
    chosen, covered, per_week = [], set(), {w: 0 for w in BYE_WEEKS}

    def options(team):
        return [(w, g) for w in BYE_WEEKS
                if per_week[w] < MAX_GAMES_OFF_PER_WEEK
                for g in weeks[w] if team in g
                and g[0] not in covered and g[1] not in covered]

    def search():
        open_teams = [t for t in sorted(DIVISIONS) if t not in covered]
        if not open_teams:
            return True
        candidates = min((options(t) for t in open_teams), key=len)
        for index in rng.permutation(len(candidates)):
            week, game = candidates[index]
            chosen.append((week, game))
            covered.update(game)
            per_week[week] += 1
            if search():
                return True
            chosen.pop()
            covered.difference_update(game)
            per_week[week] -= 1
        return False

    if not search():
        raise RuntimeError("could not place bye weeks")
    return chosen


def generate_schedule(season, rng) -> list:
    """17 games and one bye over 18 weeks, 6 of them inside the division.

    Not the NFL's real formula: opponents rotate by division, not by standings.
    """
    divisional, other = _rounds(season)
    rounds = divisional + _balance_home_games(other)
    weeks = {week: list(rounds[index])
             for week, index in enumerate(rng.permutation(len(rounds)), start=1)}

    last = []
    for week, game in _pick_bye_games(weeks, rng):
        weeks[week].remove(game)
        last.append(game)
    weeks[18] = last

    games = []
    for week, pairs in weeks.items():
        days = ["Sun"] * len(pairs)
        if week < 18:
            thursday, monday = rng.choice(len(pairs), size=2, replace=False)
            days[thursday], days[monday] = "Thu", "Mon"
        games += [_game(season, week, day, home, away, context={"is_neutral": False})
                  for day, (home, away) in zip(days, pairs)]
    return _sorted(games)


def playoff_seeds(league, conference, rng) -> list:
    """Seven team codes: four division winners, then three wild cards.

    Ties go to point difference, then points scored, then a coin flip (a
    simplification of the NFL tiebreakers).
    """
    teams = [league.teams[c] for c in sorted(league.teams)
             if league.teams[c].conference == conference]
    coin = dict(zip((t.team for t in teams), rng.random(len(teams))))
    ranked = sorted(teams, reverse=True, key=lambda t: (
        t.win_pct, t.points_for - t.points_against, t.points_for, coin[t.team]))
    winners, divisions = [], set()
    for team in ranked:
        if team.division not in divisions:
            divisions.add(team.division)
            winners.append(team)
    wild_cards = [t for t in ranked if t not in winners][:3]
    return [t.team for t in winners + wild_cards]


def playoff_games(season, week, alive) -> list:
    """This round's games. ``alive`` maps conference to surviving seeds in order.

    7 left: 2v7, 3v6, 4v5. 4 or 2 left: best remaining hosts worst. One per
    conference: the Super Bowl, on neutral ground.
    """
    conferences = sorted(alive)
    if all(len(alive[c]) == 1 for c in conferences):
        home, away = (alive[c][0] for c in
                      (conferences if season % 2 else conferences[::-1]))
        return [_game(season, week, "Sun", home, away, is_playoff=True,
                      context={"is_neutral": True, "is_super_bowl": True})]
    games = []
    for conference in conferences:
        seeds = alive[conference]
        playing = seeds[1:] if len(seeds) % 2 else seeds  # top seed rests
        games += [_game(season, week, "Sun", playing[i], playing[-1 - i],
                        is_playoff=True, context={"is_neutral": False})
                  for i in range(len(playing) // 2)]
    return games

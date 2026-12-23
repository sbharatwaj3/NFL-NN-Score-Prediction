"""Tenure and historical win rate for head coaches, GMs and owners.

One row per team per game (2015-2025). Every value describes the person as
they stood BEFORE that game.

- ``*_tenure_seasons``: completed seasons in the current stint with this team.
- ``coach_tenure_games``: games coached in the current stint.
- ``*_games`` / ``*_win_pct``: career games since 1999, across teams, and the
  win rate over them, shrunk as (wins + 3) / (games + 6); a tie is half a win.
  A GM or owner is credited with the team's results in the seasons they held
  the job at Week 1.

Usage (from the repo root):
    python src/data/staff_history.py
"""

import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.data.constants import GAME_ID, SEASON, SEASONS, TEAM, TEAM_MAP, WEEK

ROOT = Path(__file__).resolve().parents[2]
RAW_HISTORY = ROOT / "data" / "raw" / "schedules_history.parquet"
ARCHETYPES = ROOT / "data" / "org_archetypes.csv"
PRE_2015 = ROOT / "data" / "org_history_pre2015.csv"
OUTPUT = ROOT / "data" / "processed" / "staff_history.parquet"

ROLES = ("coach", "gm", "owner")
OWNER_ARCHETYPES = {1: "hands_off", 2: "involved", 3: "meddling"}


def holders_by_season(archetypes: pd.DataFrame, pre_2015: pd.DataFrame) -> dict:
    """Map (role, team, season) to (name, first season of the stint)."""
    seasons = {}
    for row in pre_2015.itertuples(index=False):
        for season in range(row.first_season, row.last_season + 1):
            seasons[(row.role, row.team, season)] = row.name
    for row in archetypes.itertuples(index=False):
        for season in range(row.season_start, row.season_end + 1):
            seasons[("gm", row.team, season)] = row.gm_name
            seasons[("owner", row.team, season)] = row.owner_name

    holders = {}
    for role, team, season in sorted(seasons):
        name = seasons[(role, team, season)]
        previous = holders.get((role, team, season - 1))
        start = previous[1] if previous and previous[0] == name else season
        holders[(role, team, season)] = (name, start)
    return holders


def team_games(schedules: pd.DataFrame) -> pd.DataFrame:
    """One row per team per completed game, in chronological order."""
    games = schedules[schedules["home_score"].notna()]
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        margin = games[f"{side}_score"] - games[f"{other}_score"]
        sides.append(pd.DataFrame({
            GAME_ID: games[GAME_ID], SEASON: games[SEASON], WEEK: games[WEEK],
            "gameday": games["gameday"],
            TEAM: games[f"{side}_team"].replace(TEAM_MAP),
            "coach": games[f"{side}_coach"],
            "result": (margin > 0) + 0.5 * (margin == 0),
        }))
    return pd.concat(sides).sort_values(
        [SEASON, WEEK, "gameday", GAME_ID, TEAM], kind="mergesort")


def build_staff_history(schedules, archetypes, pre_2015) -> pd.DataFrame:
    """Walk every game in order, recording each person's record beforehand."""
    holders = holders_by_season(archetypes, pre_2015)
    records: dict = {}  # (role, name) -> [games, wins]
    coach_stints: dict = {}  # team -> [coach, first season, games]
    rows = []
    for game in team_games(schedules).itertuples(index=False):
        season, team = game.season, game.team
        stint = coach_stints.get(team)
        if stint is None or stint[0] != game.coach:
            stint = coach_stints[team] = [game.coach, season, 0]

        row = {GAME_ID: game.game_id, SEASON: season, WEEK: game.week,
               TEAM: team, "coach_tenure_games": stint[2]}
        current = {"coach": (game.coach, stint[1]),
                   "gm": holders.get(("gm", team, season)),
                   "owner": holders.get(("owner", team, season))}
        for role in ROLES:
            if current[role] is None:  # before the table's coverage
                continue
            name, start = current[role]
            record = records.setdefault((role, name), [0, 0.0])
            row[role] = name
            row[f"{role}_tenure_seasons"] = season - start
            row[f"{role}_games"] = record[0]
            row[f"{role}_win_pct"] = (record[1] + 3) / (record[0] + 6)
            record[0] += 1
            record[1] += game.result
        stint[2] += 1
        rows.append(row)

    history = pd.DataFrame(rows)
    history = history[history[SEASON].isin(SEASONS)].reset_index(drop=True)
    counts = [c for c in history.columns if c.endswith(("_games", "_seasons"))]
    history[counts] = history[counts].astype(int)

    tiers = {(r.team, s): r.owner_meddling_tier
             for r in archetypes.itertuples(index=False)
             for s in range(r.season_start, r.season_end + 1)}
    history["owner_archetype"] = [
        OWNER_ARCHETYPES[tiers[(t, s)]]
        for t, s in zip(history[TEAM], history[SEASON])]
    return history


def load_history_schedules() -> pd.DataFrame:
    """Every schedule since 1999, cached in data/raw/."""
    if not RAW_HISTORY.exists():
        import nflreadpy

        RAW_HISTORY.parent.mkdir(parents=True, exist_ok=True)
        nflreadpy.load_schedules(True).write_parquet(RAW_HISTORY)
    schedules = pd.read_parquet(RAW_HISTORY)
    return schedules[schedules[SEASON] <= SEASONS[-1]]


def main():
    history = build_staff_history(
        load_history_schedules(), pd.read_csv(ARCHETYPES), pd.read_csv(PRE_2015))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    history.to_parquet(OUTPUT, index=False)
    print(f"{len(history):,} team-games x {history.shape[1]} columns -> {OUTPUT}")


if __name__ == "__main__":
    main()

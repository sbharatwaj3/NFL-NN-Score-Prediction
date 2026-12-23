"""Head-coach head-to-head features, one row per completed game.

All features are from the HOME coach's perspective and use only meetings that
happened before the game they describe.

Usage (from the repo root):
    python src/data/coach_h2h.py

Reads data/raw/schedules.parquet (from fetch_nfl_data.py) when present, so it
sees the same games as the on-field dataset; otherwise downloads schedules.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from scipy.stats import binomtest

from src.data.constants import GAME_ID, SEASON, SEASONS, TEAM_MAP, WEEK

RAW_SCHEDULES = (
    Path(__file__).resolve().parents[2] / "data" / "raw" / "schedules.parquet"
)
OUTPUT_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "processed"
    / "coach_h2h_features.parquet"
)

# Beta-Binomial prior: PRIOR_WINS wins in PRIOR_GAMES games (a 0.5 rate).
PRIOR_WINS = 3
PRIOR_GAMES = 6

# h2h_sig_flag thresholds.
MIN_MEETINGS = 5
MAX_PVALUE = 0.15

SORT_KEYS = [SEASON, WEEK, "gameday", GAME_ID]
OUTPUT_COLUMNS = [
    GAME_ID,
    "home_team",
    "away_team",
    "home_coach",
    "away_coach",
    "prior_games",
    "h2h_shrunk_rate",
    "h2h_pvalue",
    "h2h_sig_flag",
]


def _replay(games: pd.DataFrame, records: dict):
    """Yield each completed game in order with its pair's record so far.

    ``records`` is filled per coach pair (order-independent) with meetings,
    ties and wins by coach. A game's result is added only after the caller
    has seen the record as it stood before that game.
    """
    games = games[games["home_score"].notna()].copy()
    for column in ("home_team", "away_team"):
        games[column] = games[column].replace(TEAM_MAP)
    games = games.sort_values(SORT_KEYS, kind="mergesort")

    # A missing coach would silently merge unrelated games into one "pair".
    missing = games[["away_score", "home_coach", "away_coach"]].isna().any(axis=1)
    if missing.any():
        raise ValueError(
            "Completed games missing a coach or away score: "
            f"{games.loc[missing, GAME_ID].tolist()}"
        )

    for game in games.itertuples(index=False):
        home, away = game.home_coach, game.away_coach
        record = records.setdefault(
            frozenset((home, away)), {"games": 0, "ties": 0, "wins": {}}
        )
        yield game, record

        record["games"] += 1
        if game.home_score == game.away_score:
            record["ties"] += 1
        else:
            winner = home if game.home_score > game.away_score else away
            record["wins"][winner] = record["wins"].get(winner, 0) + 1


def _shrunk_rate(wins: float, ties: int, games: int) -> float:
    return (wins + 0.5 * ties + PRIOR_WINS) / (games + PRIOR_GAMES)


def build_h2h_features(games: pd.DataFrame) -> pd.DataFrame:
    """Compute pre-game coach head-to-head features.

    ``games`` needs game_id, season, week, gameday, home_team, away_team,
    home_coach, away_coach, home_score and away_score. Games without a score
    are dropped. The input is not modified.
    """
    rows = []
    for game, record in _replay(games, {}):
        prior_games = record["games"]
        home_wins = record["wins"].get(game.home_coach, 0)
        decisive = prior_games - record["ties"]
        pvalue = binomtest(home_wins, decisive, 0.5).pvalue if decisive else 1.0
        rows.append(
            {
                GAME_ID: getattr(game, GAME_ID),
                "home_team": game.home_team,
                "away_team": game.away_team,
                "home_coach": game.home_coach,
                "away_coach": game.away_coach,
                "prior_games": prior_games,
                "h2h_shrunk_rate": _shrunk_rate(home_wins, record["ties"], prior_games),
                "h2h_pvalue": float(pvalue),
                "h2h_sig_flag": int(
                    prior_games >= MIN_MEETINGS and pvalue < MAX_PVALUE
                ),
            }
        )
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def final_pair_records(games: pd.DataFrame) -> pd.DataFrame:
    """Each coach pair's record after its last game, led by the winning coach.

    For reporting only: it includes every result, so never use it as a feature.
    """
    records: dict = {}
    for _ in _replay(games, records):
        pass

    rows = []
    for pair, record in records.items():
        coach, opponent = sorted(pair, key=lambda c: (-record["wins"].get(c, 0), c))
        wins = record["wins"].get(coach, 0)
        rows.append(
            {
                "coach": coach,
                "opponent": opponent,
                "games": record["games"],
                "wins": wins,
                "losses": record["wins"].get(opponent, 0),
                "ties": record["ties"],
                "shrunk_rate": _shrunk_rate(wins, record["ties"], record["games"]),
            }
        )
    return pd.DataFrame(rows)


def load_games(seasons: list[int] = SEASONS) -> pd.DataFrame:
    """Schedules (regular season and playoffs): local raw file, else nflverse."""
    if RAW_SCHEDULES.exists():
        games = pd.read_parquet(RAW_SCHEDULES)
        return games[games[SEASON].isin(seasons)]

    import nflreadpy

    return nflreadpy.load_schedules(seasons).to_pandas()


def main() -> None:
    features = build_h2h_features(load_games())
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUTPUT_PATH, index=False)
    print(f"Wrote {len(features)} rows to {OUTPUT_PATH}")
    print(f"Games with h2h_sig_flag = 1: {int(features['h2h_sig_flag'].sum())}")


if __name__ == "__main__":
    main()

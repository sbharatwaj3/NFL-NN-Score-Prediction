"""Add each game's actual box score to the joined Phase 1 dataset.

Writes data/processed/nn_master_games.parquet: every column of
team_week_features.parquet plus the ten box-score targets and the
``*_post_*`` efficiency stats.

``*_post_*`` columns and the targets describe the game itself. Use them only as
history for LATER games, never as inputs for the game on their own row.

Usage (from the repo root, after build_features.py):
    python src/model/extract_targets.py
"""

import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.data.build_features import OUTPUT as FEATURES
from src.data.clean_and_engineer import (
    PBP_COLUMNS, RAW_DIR, standardize_teams, team_game_stats)
from src.data.constants import GAME_ID, TEAM

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "processed" / "nn_master_games.parquet"

BOX_STATS = ["pass_yards", "rush_yards", "pass_tds", "rush_tds", "turnovers"]
SCORE_TARGETS = ["home_score", "away_score"]
BOX_TARGETS = [f"{side}_{stat}" for side in ("home", "away") for stat in BOX_STATS]

# Per-game stat from the Phase 1 pipeline -> name in the master table.
FROM_PHASE_1 = {
    "turnovers_committed": "turnovers",  # interceptions + fumbles lost
    "off_epa_per_play": "post_off_epa",
    "off_success_rate": "post_success_rate",
    "pass_epa_per_play": "post_pass_epa",
    "rush_epa_per_play": "post_rush_epa",
    "plays": "post_plays",
    "pass_rate": "post_pass_rate",
    "yards_per_play": "post_yards_per_play",
}
POST_STATS = [name for name in FROM_PHASE_1.values() if name.startswith("post_")]

YARDAGE_COLUMNS = ["passing_yards", "rushing_yards", "lateral_rushing_yards",
                   "pass_touchdown", "rush_touchdown"]


def box_score_totals(pbp: pd.DataFrame) -> pd.DataFrame:
    """Yards and touchdowns per game and team.

    Passing yards are gross, as in a quarterback's stat line: yards lost to
    sacks are not subtracted.
    """
    pbp = standardize_teams(pbp, ["posteam"])
    # Yards gained after a lateral are stored apart from the original rusher's.
    pbp["all_rushing_yards"] = (
        pbp["rushing_yards"].fillna(0) + pbp["lateral_rushing_yards"].fillna(0))
    totals = pbp.groupby([GAME_ID, "posteam"]).agg(
        pass_yards=("passing_yards", "sum"),
        rush_yards=("all_rushing_yards", "sum"),
        pass_tds=("pass_touchdown", "sum"),
        rush_tds=("rush_touchdown", "sum"),
    )
    # Targets must be >= 0; only NE's -1 rushing yards in 2021_04_TB_NE is lower.
    return totals.clip(lower=0).rename_axis([GAME_ID, TEAM]).reset_index()


def build_master(features: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    """Return ``features`` with both teams' actual game stats joined on."""
    actual = team_game_stats(pbp, features)[[GAME_ID, TEAM, *FROM_PHASE_1]]
    actual = actual.rename(columns=FROM_PHASE_1).merge(
        box_score_totals(pbp), on=[GAME_ID, TEAM], how="left",
        validate="one_to_one")

    master = features
    for side in ("home", "away"):
        master = master.merge(
            actual.rename(columns={
                c: f"{side}_{c}" for c in actual.columns if c != GAME_ID}),
            on=[GAME_ID, f"{side}_team"], how="left", validate="one_to_one")

    added = BOX_TARGETS + [f"{side}_{stat}" for side in ("home", "away")
                           for stat in POST_STATS]
    missing = [c for c in SCORE_TARGETS + added if master[c].isna().any()]
    if missing:
        raise ValueError(f"missing values in: {missing}")
    master[BOX_TARGETS] = master[BOX_TARGETS].astype(int)

    targets = SCORE_TARGETS + BOX_TARGETS
    return master[[c for c in master.columns if c not in targets] + targets]


def main():
    master = build_master(
        pd.read_parquet(FEATURES),
        pd.read_parquet(RAW_DIR / "pbp.parquet",
                        columns=PBP_COLUMNS + YARDAGE_COLUMNS))
    master.to_parquet(OUTPUT, index=False)
    print(f"{len(master):,} games x {master.shape[1]} columns -> {OUTPUT}")
    print(master[SCORE_TARGETS + BOX_TARGETS].agg(["mean", "min", "max"])
          .T.round(2).to_string())


if __name__ == "__main__":
    main()

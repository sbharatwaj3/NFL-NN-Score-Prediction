"""Join the coach, staff, rookie and roster features onto the on-field dataset.

One row per completed game, keyed on ``game_id``. Values are NOT scaled: fit
any scaler on the training split only, at modelling time.

Usage (from the repo root, after clean_and_engineer.py, coach_h2h.py,
staff_history.py, rookie_impact.py and
roster_strength.py):
    python src/data/build_features.py
"""

import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.data.constants import GAME_ID, SEASON, TEAM

ROOT = Path(__file__).resolve().parents[2]
ONFIELD = ROOT / "data" / "processed" / "onfield_team_week.parquet"
H2H = ROOT / "data" / "processed" / "coach_h2h_features.parquet"
ARCHETYPES = ROOT / "data" / "org_archetypes.csv"
STAFF = ROOT / "data" / "processed" / "staff_history.parquet"
ROOKIES = ROOT / "data" / "processed" / "rookie_team_class.parquet"
ROSTERS = ROOT / "data" / "processed" / "roster_strength.parquet"
OUTPUT = ROOT / "data" / "processed" / "team_week_features.parquet"

H2H_FEATURES = {
    "home_coach": "home_coach",
    "away_coach": "away_coach",
    "prior_games": "h2h_prior_games",
    "h2h_shrunk_rate": "h2h_shrunk_rate",
    "h2h_pvalue": "h2h_pvalue",
    "h2h_sig_flag": "h2h_sig_flag",
}
TIERS = ["owner_meddling_tier", "gm_aggressiveness_tier"]
STAFF_FEATURES = [
    "coach_tenure_games", "coach_tenure_seasons", "coach_games", "coach_win_pct",
    "gm_tenure_seasons", "gm_games", "gm_win_pct",
    "owner_tenure_seasons", "owner_games", "owner_win_pct",
]
ROOKIE_FEATURES = ["rookie_picks", "rookie_proj_snaps", "rookie_proj_starters"]
ROSTER_FEATURES = ["qb_out", "qb_delta", "off_missing", "def_missing", "qb_value",
                   "skill_value", "line_value", "front_value", "secondary_value"]
TARGET_COLUMNS = ["home_score", "away_score"]


def tiers_by_season(archetypes: pd.DataFrame) -> pd.DataFrame:
    """Expand each inclusive season range to one row per team and season."""
    rows = archetypes.assign(**{SEASON: [
        list(range(start, end + 1)) for start, end in
        zip(archetypes["season_start"], archetypes["season_end"])
    ]}).explode(SEASON)
    rows[SEASON] = rows[SEASON].astype(int)
    return rows[[TEAM, SEASON, *TIERS]]


def build_features(onfield, h2h, archetypes, staff, rookies,
                   lineups) -> pd.DataFrame:
    """Return ``onfield`` with the new columns added; inputs unchanged."""
    # The team columns come along in the join so a mismatch cannot pass silently.
    keys = [GAME_ID, "home_team", "away_team"]
    dataset = onfield.merge(
        h2h[keys + list(H2H_FEATURES)].rename(columns=H2H_FEATURES),
        on=keys, how="left", validate="one_to_one")

    tiers = tiers_by_season(archetypes)
    for side in ("home", "away"):
        renamed = tiers.rename(columns={
            TEAM: f"{side}_team", **{c: f"{side}_{c}" for c in TIERS}})
        dataset = dataset.merge(
            renamed, on=[f"{side}_team", SEASON], how="left",
            validate="many_to_one")

        for table, names in ((staff, STAFF_FEATURES), (lineups, ROSTER_FEATURES)):
            renamed = table[[GAME_ID, TEAM, *names]].rename(columns={
                TEAM: f"{side}_team", **{c: f"{side}_{c}" for c in names}})
            dataset = dataset.merge(
                renamed, on=[GAME_ID, f"{side}_team"], how="left",
                validate="one_to_one")

        renamed = rookies[[TEAM, SEASON, *ROOKIE_FEATURES]].rename(columns={
            TEAM: f"{side}_team",
            **{c: f"{side}_{c}" for c in ROOKIE_FEATURES}})
        dataset = dataset.merge(
            renamed, on=[f"{side}_team", SEASON], how="left",
            validate="many_to_one")

    added = [*H2H_FEATURES.values(), *(
        f"{side}_{c}" for side in ("home", "away")
        for c in TIERS + STAFF_FEATURES + ROSTER_FEATURES + ROOKIE_FEATURES)]
    missing = [c for c in added if dataset[c].isna().any()]
    if missing:
        games = dataset.loc[dataset[missing].isna().any(axis=1), GAME_ID]
        raise ValueError(
            f"missing {missing} for {len(games)} games, e.g. {games.head().tolist()}")

    integers = [c for c in added if c.endswith(
        ("_tier", "_games", "_seasons", "_picks", "_flag"))]
    dataset[integers] = dataset[integers].astype(int)
    return dataset[[c for c in dataset.columns if c not in TARGET_COLUMNS]
                   + TARGET_COLUMNS]


def main():
    dataset = build_features(
        pd.read_parquet(ONFIELD), pd.read_parquet(H2H), pd.read_csv(ARCHETYPES),
        pd.read_parquet(STAFF), pd.read_parquet(ROOKIES),
        pd.read_parquet(ROSTERS))
    dataset.to_parquet(OUTPUT, index=False)
    print(f"{len(dataset):,} games x {dataset.shape[1]} columns -> {OUTPUT}")


if __name__ == "__main__":
    main()

"""Project rookie-season impact from draft capital (round and pick).

For each draft class, the projection for a capital bucket is what players in
that bucket did as rookies in EARLIER classes only:

- ``proj_snap_share``: mean share of the season's games on the field (the
  larger of offensive or defensive snap share per game, missed games as zero).
- ``proj_starter_rate``: share of those players who averaged at least half.

Two outputs: the projection table (draft_season x bucket) and each team's
summed projection for its class, keyed on (team, season).

Usage (from the repo root, after fetch_nfl_data.py):
    python src/data/rookie_impact.py
"""

import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.data.constants import SEASON, SEASONS, TEAM, TEAM_MAP

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROJECTION_OUTPUT = PROCESSED / "rookie_impact_projection.parquet"
CLASS_OUTPUT = PROCESSED / "rookie_team_class.parquet"

# nflverse has no snap counts for 2012, so the warm-up starts in 2013.
WARMUP_SEASONS = [2013, 2014]
# The draft table uses Pro Football Reference team codes.
DRAFT_TEAM_MAP = {
    **TEAM_MAP, "GNB": "GB", "KAN": "KC", "LAR": "LA", "LVR": "LV",
    "NOR": "NO", "NWE": "NE", "SDG": "LAC", "SFO": "SF", "TAM": "TB",
}
STARTER_SHARE = 0.5


def capital_bucket(round_: int, pick: int) -> str:
    if round_ == 1:
        return "R1 top 10" if pick <= 10 else "R1 11+"
    return f"R{round_}"


def rookie_seasons(picks: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """Each drafted player's share of snaps in their first season."""
    snaps = snaps[snaps["game_type"] == "REG"]
    season_games = snaps.groupby(SEASON)["week"].nunique() - 1  # less the bye
    share = snaps[["offense_pct", "defense_pct"]].max(axis=1)
    totals = share.groupby([snaps[SEASON], snaps["pfr_player_id"]]).sum()

    out = picks.copy()
    keys = pd.MultiIndex.from_arrays([out[SEASON], out["pfr_player_id"]])
    out["snap_share"] = (
        totals.reindex(keys).fillna(0).to_numpy()
        / season_games.reindex(out[SEASON]).to_numpy())
    out["snap_share"] = out["snap_share"].clip(upper=1)
    return out


def build_projection(picks, snaps, seasons=SEASONS) -> pd.DataFrame:
    """Projection per draft class and bucket from strictly earlier classes."""
    history = rookie_seasons(picks, snaps)
    history["capital_bucket"] = [
        capital_bucket(r, p) for r, p in zip(history["round"], history["pick"])]
    tables = []
    for season in seasons:
        earlier = history[history[SEASON] < season]
        table = earlier.groupby("capital_bucket").agg(
            prior_picks=("snap_share", "size"),
            proj_snap_share=("snap_share", "mean"),
            proj_starter_rate=(
                "snap_share", lambda s: (s >= STARTER_SHARE).mean()),
        ).reset_index()
        table.insert(0, SEASON, season)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def build_team_classes(picks, projection) -> pd.DataFrame:
    """Sum each team's projected rookie impact for each of its draft classes."""
    picks = picks[picks[SEASON].isin(projection[SEASON])].copy()
    picks[TEAM] = picks[TEAM].replace(DRAFT_TEAM_MAP)
    picks["capital_bucket"] = [
        capital_bucket(r, p) for r, p in zip(picks["round"], picks["pick"])]
    merged = picks.merge(
        projection, on=[SEASON, "capital_bucket"], how="left",
        validate="many_to_one")
    if merged["proj_snap_share"].isna().any():
        raise ValueError("a pick has no earlier class in its capital bucket")
    return merged.groupby([SEASON, TEAM]).agg(
        rookie_picks=("pick", "size"),
        rookie_proj_snaps=("proj_snap_share", "sum"),
        rookie_proj_starters=("proj_starter_rate", "sum"),
    ).reset_index()


def with_warmup(name: str, loader_name: str) -> pd.DataFrame:
    """The fetched table plus the warm-up seasons (downloaded once)."""
    path = RAW_DIR / f"{name}_rookie_warmup.parquet"
    if not path.exists():
        import nflreadpy

        getattr(nflreadpy, loader_name)(WARMUP_SEASONS).write_parquet(path)
    current = pd.read_parquet(RAW_DIR / f"{name}.parquet")
    return pd.concat([pd.read_parquet(path), current], ignore_index=True)


def main():
    picks = with_warmup("draft_picks", "load_draft_picks")
    snaps = with_warmup("snap_counts", "load_snap_counts")
    projection = build_projection(picks, snaps)
    classes = build_team_classes(picks, projection)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    projection.to_parquet(PROJECTION_OUTPUT, index=False)
    classes.to_parquet(CLASS_OUTPUT, index=False)
    print(f"{len(projection)} projection rows -> {PROJECTION_OUTPUT}")
    print(f"{len(classes)} team classes -> {CLASS_OUTPUT}")
    print(projection[projection[SEASON] == SEASONS[-1]].to_string(index=False))


if __name__ == "__main__":
    main()

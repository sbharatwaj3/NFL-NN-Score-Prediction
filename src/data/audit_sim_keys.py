"""Report player-ID coverage and data gaps in the tables the simulator needs.

Usage (from the repo root, after fetch_nfl_data.py):
    python src/data/audit_sim_keys.py
"""

import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polars as pl

from src.data.constants import SEASONS, TEAM_MAP

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TABLES = ["rosters_weekly", "injuries", "snap_counts", "contracts", "trades"]
ID_NAMES = ["gsis_id", "pfr_id", "pfr_player_id", "otc_id", "espn_id", "pff_id",
            "sportradar_id"]


def match_rate(left, right, left_on, right_on=None):
    """Return (matched, total) rows of ``left`` that find a key in ``right``.

    Rows with a null or blank key count as unmatched.
    """
    right_on = right_on or left_on
    keys = right.select(
        pl.col(old).alias(new) for old, new in zip(right_on, left_on)
    ).drop_nulls().unique()
    matched = left.join(keys, on=left_on, how="semi").height
    return matched, left.height


def missing_pct(frame, column, zero_is_missing=False):
    """Percent of rows where ``column`` is null, blank or (optionally) zero."""
    value = pl.col(column)
    missing = value.is_null()
    if frame.schema[column] == pl.String:
        missing = missing | (value.str.strip_chars() == "")
    if zero_is_missing:
        missing = missing | (value == 0)
    return 100 * frame.select(missing.fill_null(True).sum()).item() / frame.height


def contract_seasons(contracts):
    """One row per (player, season) covered by a contract with usable terms."""
    return (
        contracts.filter(
            pl.col("gsis_id").is_not_null()
            & (pl.col("year_signed") > 0) & (pl.col("years") > 0))
        .with_columns(
            season=pl.int_ranges("year_signed", pl.col("year_signed") + pl.col("years")))
        .explode("season")
        .with_columns(
            years_remaining=pl.col("year_signed") + pl.col("years") - pl.col("season"))
    )


def fmt(rate):
    matched, total = rate
    return f"{100 * matched / total:6.2f}%  ({matched:,} / {total:,})"


def load(raw_dir=RAW_DIR):
    tables = {name: pl.read_parquet(Path(raw_dir) / f"{name}.parquet")
              for name in TABLES}
    # Blank IDs are as useless as nulls; injuries stores season/week as floats.
    for name, frame in tables.items():
        ids = [c for c in ID_NAMES if c in frame.columns and frame.schema[c] == pl.String]
        frame = frame.with_columns(pl.col(c).replace("", None) for c in ids)
        if name == "injuries":
            frame = frame.with_columns(pl.col("season", "week").cast(pl.Int32))
        tables[name] = frame
    return tables


def report(tables):
    rosters, injuries, snaps, contracts, trades = (tables[n] for n in TABLES)
    window = [SEASONS[0], SEASONS[-1]]

    print("=" * 72)
    print("1. PLAYER ID COLUMNS  (percent of rows missing the ID)")
    for name, frame in tables.items():
        ids = [f"{c} ({missing_pct(frame, c):.1f}%)"
               for c in ID_NAMES if c in frame.columns]
        print(f"  {name:15s} {frame.height:>8,} rows: {', '.join(ids)}")

    print("\n2. JOIN MATCH RATES")
    print("  injuries -> rosters_weekly on gsis_id")
    print("    same season+week :", fmt(match_rate(
        injuries, rosters, ["season", "week", "gsis_id"])))
    print("    same season      :", fmt(match_rate(
        injuries, rosters, ["season", "gsis_id"])))

    print("  snap_counts -> rosters_weekly on pfr_player_id = pfr_id")
    print("    same season+week :", fmt(match_rate(
        snaps, rosters, ["season", "week", "pfr_player_id"],
        ["season", "week", "pfr_id"])))
    print("    any season       :", fmt(match_rate(
        snaps, rosters, ["pfr_player_id"], ["pfr_id"])))
    print("    distinct players :", fmt(match_rate(
        snaps.select("pfr_player_id").unique(), rosters,
        ["pfr_player_id"], ["pfr_id"])))

    print("  rosters_weekly players <-> contracts on gsis_id")
    roster_players = rosters.select("gsis_id").drop_nulls().unique()
    print("    roster players with any contract :",
          fmt(match_rate(roster_players, contracts, ["gsis_id"])))
    recent = contracts.filter(pl.col("year_signed").is_between(*window))
    print(f"    {window[0]}-{window[1]} contracts on a roster  :",
          fmt(match_rate(recent, rosters, ["gsis_id"])))
    player_seasons = rosters.select("season", "gsis_id").drop_nulls().unique()
    in_force = contract_seasons(contracts)
    print("    roster player-seasons with a contract in force :",
          fmt(match_rate(player_seasons, in_force, ["season", "gsis_id"])))

    print("  trades -> rosters_weekly on pfr_id (player rows only, in window)")
    traded = trades.filter(
        pl.col("pfr_id").is_not_null() & pl.col("season").is_between(*window))
    print("    traded players   :", fmt(match_rate(traded, rosters, ["pfr_id"])))

    print("\n3. MISSING VALUES IN SIMULATION COLUMNS")
    rows = [
        ("rosters_weekly", rosters, "position", False),
        ("rosters_weekly", rosters, "birth_date", False),
        ("injuries", injuries, "position", False),
        ("injuries", injuries, "report_status", False),
        ("snap_counts", snaps, "position", False),
        ("contracts", contracts, "position", False),
        ("contracts", contracts, "date_of_birth", False),
        ("contracts", contracts, "apy", True),
        ("contracts", contracts, "years", True),
        ("contracts", contracts, "year_signed", True),
    ]
    for name, frame, column, zero in rows:
        print(f"  {name:15s} {column:15s} {missing_pct(frame, column, zero):6.2f}%")
    print("  `age` and `years_remaining` are not columns in the source data:")
    print("    age             = derive from rosters_weekly.birth_date")
    print("    years_remaining = derive as year_signed + years - season")
    statuses = injuries["report_status"].value_counts(sort=True)
    print("  report_status values:", {
        str(k): v for k, v in statuses.iter_rows()})

    print("\n4. TEAM CODES THAT NEED MAPPING BEFORE JOINS")
    current = set(rosters.filter(pl.col("season") == SEASONS[-1])["team"].drop_nulls())
    current = {TEAM_MAP.get(t, t) for t in current}
    for name, frame in tables.items():
        for column in ("team", "gave", "received"):
            if column not in frame.columns:
                continue
            codes = set(frame[column].drop_nulls())
            unknown = sorted(c for c in codes if TEAM_MAP.get(c, c) not in current)
            legacy = sorted(c for c in codes if c in TEAM_MAP)
            if unknown:
                print(f"  {name}.{column}: {len(unknown)} values are not team codes,"
                      f" e.g. {unknown[:5]}")
            elif legacy:
                print(f"  {name}.{column}: legacy codes {legacy} (apply TEAM_MAP)")
            else:
                print(f"  {name}.{column}: already current")
    print("=" * 72)


if __name__ == "__main__":
    report(load())

"""Pull raw 2015-2025 NFL data via nflreadpy and save it as Parquet.

Usage (from the repo root):
    python src/data/fetch_nfl_data.py [--skip-existing]
"""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import nflreadpy as nfl

from src.data.constants import SEASONS

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# Contracts and trades are not filtered by season: older deals and trades are
# still needed to describe rosters inside the SEASONS window.
LOADERS = {
    "schedules": lambda: nfl.load_schedules(SEASONS),
    "pbp": lambda: nfl.load_pbp(SEASONS),
    "rosters_weekly": lambda: nfl.load_rosters_weekly(SEASONS),
    "injuries": lambda: nfl.load_injuries(SEASONS),
    "snap_counts": lambda: nfl.load_snap_counts(SEASONS),
    "draft_picks": lambda: nfl.load_draft_picks(SEASONS),
    "contracts": lambda: nfl.load_contracts(),
    "trades": lambda: nfl.load_trades(),
    # One season before the window, used only for the league-average priors
    # that seed 2015 Week 1 (using 2015 itself would leak future games).
    "schedules_warmup": lambda: nfl.load_schedules([SEASONS[0] - 1]),
    "pbp_warmup": lambda: nfl.load_pbp([SEASONS[0] - 1]),
}


def fetch_all(raw_dir=RAW_DIR, skip_existing=False, loaders=LOADERS):
    """Download each dataset to ``raw_dir/<name>.parquet``."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    for name, loader in loaders.items():
        path = raw_dir / f"{name}.parquet"
        if skip_existing and path.exists():
            print(f"[skip] {name}: {path.name} already exists")
            continue

        print(f"[pull] {name} ...", flush=True)
        frame = loader()
        # Write to a temp file first so an interrupted run never leaves a
        # truncated file that --skip-existing would later trust.
        tmp = path.with_suffix(".parquet.tmp")
        frame.write_parquet(tmp)
        tmp.replace(path)
        print(f"       {frame.height:,} rows x {frame.width} cols -> {path.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="do not redownload files already present in data/raw/",
    )
    args = parser.parse_args(argv)
    fetch_all(skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()

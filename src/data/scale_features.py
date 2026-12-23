"""Standardize continuous features, fitting on the training seasons only.

Writes a scaled copy of the joined dataset and the fitted means and scales.
The unscaled file is left as it is. Targets, keys, flags and tiers are not
scaled.

Usage (from the repo root, after build_features.py):
    python src/data/scale_features.py
"""

import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.constants import SEASON, WEEK

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "processed" / "team_week_features.parquet"
OUTPUT = ROOT / "data" / "processed" / "team_week_features_scaled.parquet"
SCALER = ROOT / "data" / "processed" / "feature_scaler.json"

TRAIN_SEASONS = range(2015, 2023)  # from the build plan's Phase 3 split
NOT_SCALED = {SEASON, WEEK, "home_score", "away_score", "div_game",
              "weather_imputed"}


def continuous_columns(dataset: pd.DataFrame) -> list[str]:
    return [
        c for c in dataset.select_dtypes(include="number").columns
        if c not in NOT_SCALED and not c.startswith("is_")
        and not c.endswith(("_flag", "_tier"))
    ]


def scale(dataset: pd.DataFrame, train_seasons=TRAIN_SEASONS):
    """Return (scaled copy, {column: {mean, scale}}) fitted on training rows."""
    columns = continuous_columns(dataset)
    train = dataset.loc[dataset[SEASON].isin(train_seasons), columns]
    scaler = StandardScaler().fit(train.astype(float))
    scaled = dataset.copy()
    scaled[columns] = scaler.transform(dataset[columns].astype(float))
    parameters = {
        column: {"mean": float(mean), "scale": float(deviation)}
        for column, mean, deviation in zip(columns, scaler.mean_, scaler.scale_)
    }
    return scaled, parameters


def main():
    scaled, parameters = scale(pd.read_parquet(INPUT))
    scaled.to_parquet(OUTPUT, index=False)
    SCALER.write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    print(f"Scaled {len(parameters)} columns -> {OUTPUT}")


if __name__ == "__main__":
    main()

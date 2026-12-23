"""Shared constants for the NFL score prediction pipeline."""

# Seasons covered by the project (2015 through 2025 inclusive).
SEASONS = list(range(2015, 2026))

# Standardize relocated-franchise abbreviations used by nflfastR to the
# current 3-letter codes. Apply to every team column before any join.
TEAM_MAP = {
    "OAK": "LV",   # Oakland Raiders -> Las Vegas Raiders
    "SD": "LAC",   # San Diego Chargers -> Los Angeles Chargers
    "STL": "LA",   # St. Louis Rams -> Los Angeles Rams
}

# Standard join keys shared across all datasets.
SEASON = "season"
WEEK = "week"
GAME_ID = "game_id"
TEAM = "team"

JOIN_KEYS = [SEASON, WEEK, GAME_ID, TEAM]

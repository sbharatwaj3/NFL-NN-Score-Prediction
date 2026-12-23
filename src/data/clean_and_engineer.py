"""Build the leak-free on-field dataset: one row per completed game.

Usage (from the repo root, after fetch_nfl_data.py):
    python src/data/clean_and_engineer.py

Every ``home_*`` / ``away_*`` feature describes a team as it stood BEFORE that
game. Only ``home_score`` and ``away_score`` (the targets) describe the game
itself.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data.constants import GAME_ID, SEASON, TEAM, TEAM_MAP, WEEK

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed" / "onfield_team_week.parquet"

# Per-team, per-game stat -> name of its pre-game rolling feature.
FEATURE_NAMES = {
    "points_scored": "ppg",
    "points_allowed": "papg",
    "off_epa_per_play": "off_epa",
    "def_epa_per_play": "def_epa",
    "off_success_rate": "off_success_rate",
    "def_success_rate": "def_success_rate",
    "pass_epa_per_play": "pass_epa",
    "rush_epa_per_play": "rush_epa",
    "turnovers_committed": "turnovers_committed",
    "turnovers_forced": "turnovers_forced",
    "def_pass_epa_per_play": "def_pass_epa_allowed",
    "def_rush_epa_per_play": "def_rush_epa_allowed",
    "plays": "plays_per_game",
    "pass_rate": "pass_rate",
    "yards_per_play": "yards_per_play",
}
GAME_STATS = list(FEATURE_NAMES)
EWMA_SPANS = (3, 5)
CARRYOVER_WEIGHT = 0.5  # share of last season kept; the rest is league mean

INDOOR_ROOFS = ["dome", "closed"]
INDOOR_TEMP, INDOOR_WIND = 70.0, 0.0
# Highest genuine reading in 2015-2025 is 36 mph.
MAX_WIND = 40.0

PBP_TEAM_COLUMNS = [
    "posteam", "defteam", "fumbled_1_team", "fumbled_2_team",
    "fumble_recovery_1_team", "fumble_recovery_2_team",
]
PBP_COLUMNS = [GAME_ID, "epa", "success", "pass", "rush", "interception",
               "fumble_lost", "weather", "yards_gained", *PBP_TEAM_COLUMNS]

CONTEXT_COLUMNS = [
    GAME_ID, SEASON, WEEK, "game_type", "gameday", "home_team", "away_team",
    "temp", "wind", "is_dome", "is_playoff", "weather_imputed", "is_neutral",
    "div_game", "home_rest", "away_rest",
]
TARGET_COLUMNS = ["home_score", "away_score"]


def standardize_teams(frame, columns):
    """Return a copy with legacy team codes mapped to current ones."""
    frame = frame.copy()
    for column in columns:
        frame[column] = frame[column].replace(TEAM_MAP)
    return frame


def use_game_reports(games, pbp):
    """Take temp and wind from the written game report wherever it has them.

    The schedule's numbers are missing or wrong for many 2021-2023 games.
    """
    reports = pbp.dropna(subset=["weather"]).drop_duplicates(GAME_ID)
    report = games[GAME_ID].map(reports.set_index(GAME_ID)["weather"]).astype("string")
    temp = report.str.extract(r"Temp:\s*(-?\d+)")[0].astype(float)
    # The first number is the sustained speed; any second one is gusts.
    wind_text = report.str.extract(r"Wind:(.*)")[0]
    wind = wind_text.str.extract(r"(\d+)")[0].astype(float)
    calm = wind_text.str.contains("calm", case=False).fillna(False).astype(bool)
    wind = wind.mask(wind.isna() & calm, 0.0)

    games = games.copy()
    games["temp"] = temp.fillna(games["temp"].astype(float))
    games["wind"] = wind.fillna(games["wind"].astype(float))
    # A dropped decimal point ("71 mph" was 7.1). Both known cases, 2016_13_NYG_PIT
    # and 2023_13_SF_PHI, agree with a weather archive once divided by ten.
    games["wind"] = games["wind"].mask(games["wind"] > MAX_WIND, games["wind"] / 10)
    return games


def clean_weather(games):
    """Add is_dome / is_playoff / weather_imputed and fill temp and wind.

    A missing outdoor value is filled from games played strictly earlier: the
    median for that stadium and calendar month, else the league-wide median.
    """
    games = games.copy()
    games["is_dome"] = games["roof"].isin(INDOOR_ROOFS).astype(int)
    games["is_playoff"] = (games["game_type"] != "REG").astype(int)
    games["weather_imputed"] = 0

    dates = pd.to_datetime(games["gameday"])
    month = dates.dt.month
    outdoor = games["is_dome"] == 0

    for column, indoor_value in (("temp", INDOOR_TEMP), ("wind", INDOOR_WIND)):
        observed = games[column].astype(float)
        filled = observed.copy()
        filled[~outdoor] = indoor_value

        for index in games.index[outdoor & observed.isna()]:
            earlier = outdoor & observed.notna() & (dates < dates[index])
            local = earlier & (month == month[index]) & (
                games["stadium_id"] == games.at[index, "stadium_id"])
            history = observed[local] if local.any() else observed[earlier]
            # Nothing earlier at all only happens at the very start of the data.
            filled[index] = history.median() if len(history) else indoor_value
            games.at[index, "weather_imputed"] = 1

        games[column] = filled
    return games


def team_game_stats(pbp, games):
    """One row per team per game with that game's own offence/defence stats."""
    pbp = standardize_teams(pbp, PBP_TEAM_COLUMNS)

    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(pd.DataFrame({
            GAME_ID: games[GAME_ID],
            SEASON: games[SEASON],
            WEEK: games[WEEK],
            "gameday": games["gameday"],
            TEAM: games[f"{side}_team"],
            "opponent": games[f"{other}_team"],
            "points_scored": games[f"{side}_score"].astype(float),
            "points_allowed": games[f"{other}_score"].astype(float),
        }))
    team_games = pd.concat(sides, ignore_index=True)

    plays = pbp[((pbp["pass"] == 1) | (pbp["rush"] == 1)) & pbp["epa"].notna()]
    keys = [GAME_ID, "posteam"]
    offense = plays.groupby(keys).agg(
        off_epa_per_play=("epa", "mean"), off_success_rate=("success", "mean"),
        plays=("epa", "size"), pass_rate=("pass", "mean"),
        yards_per_play=("yards_gained", "mean"))
    offense["plays"] = offense["plays"].astype(float)
    offense["pass_epa_per_play"] = (
        plays[plays["pass"] == 1].groupby(keys)["epa"].mean())
    offense["rush_epa_per_play"] = (
        plays[plays["rush"] == 1].groupby(keys)["epa"].mean())

    # Turnovers go to whoever lost the ball, which on returns and muffed punts
    # is not necessarily the team listed as having possession.
    interceptions = pbp.loc[pbp["interception"] == 1, [GAME_ID, "posteam"]]
    # A play can hold two lost fumbles (recovered, then fumbled straight back),
    # so each fumble is judged on who ended up with it.
    fumbles = pbp[pbp["fumble_lost"] == 1]
    lost = []
    charged = pd.Series(False, index=fumbles.index)
    for n in (1, 2):
        owner = fumbles[f"fumbled_{n}_team"]
        recovery = fumbles[f"fumble_recovery_{n}_team"]
        changed = owner.notna() & recovery.notna() & (owner != recovery)
        charged |= changed
        lost.append(pd.DataFrame(
            {GAME_ID: fumbles.loc[changed, GAME_ID], TEAM: owner[changed]}))
    # Lost with no recovering opponent recorded, e.g. out through the end zone.
    rest = fumbles[~charged]
    lost.append(pd.DataFrame(
        {GAME_ID: rest[GAME_ID], TEAM: rest["fumbled_1_team"]}))
    turnovers = pd.concat([
        interceptions.rename(columns={"posteam": TEAM}),
        *lost,
    ]).groupby([GAME_ID, TEAM]).size().rename("turnovers_committed")

    offense.index.names = [GAME_ID, TEAM]
    team_games = team_games.join(offense, on=[GAME_ID, TEAM])
    team_games = team_games.join(turnovers, on=[GAME_ID, TEAM])
    team_games["turnovers_committed"] = (
        team_games["turnovers_committed"].fillna(0).astype(float))

    # A team's defensive numbers are its opponent's offensive numbers.
    mirrored = team_games[[
        GAME_ID, TEAM, "off_epa_per_play", "off_success_rate",
        "pass_epa_per_play", "rush_epa_per_play", "turnovers_committed",
    ]].rename(columns={
        TEAM: "opponent",
        "off_epa_per_play": "def_epa_per_play",
        "off_success_rate": "def_success_rate",
        "pass_epa_per_play": "def_pass_epa_per_play",
        "rush_epa_per_play": "def_rush_epa_per_play",
        "turnovers_committed": "turnovers_forced",
    })
    return team_games.merge(
        mirrored, on=[GAME_ID, "opponent"], how="left", validate="one_to_one")


def pregame_features(team_games, baseline):
    """Rolling features describing each team before each of its games.

    ``baseline`` holds the league means used where there is no earlier season in
    ``team_games``. A team's first game of a season gets last season's ending
    value regressed halfway to last season's league mean; later games use only
    earlier games of the current season.
    """
    ordered = team_games.sort_values(
        [TEAM, SEASON, WEEK, "gameday"]).reset_index(drop=True)
    league = ordered.groupby(SEASON)[GAME_STATS].mean()

    frames = []
    previous = {}  # team -> (season, {feature suffix: ending values})
    for (team, season), games in ordered.groupby([TEAM, SEASON], sort=True):
        prior_mean = (league.loc[season - 1] if season - 1 in league.index
                      else pd.Series(baseline)[GAME_STATS])
        last_season, endings = previous.get(team, (None, None))

        shifted = games[GAME_STATS].shift(1)  # drop the game being predicted
        rolling = {"": shifted.expanding().mean()}
        for span in EWMA_SPANS:
            rolling[f"_ewm{span}"] = shifted.ewm(span=span).mean()

        out = games[[GAME_ID, SEASON, WEEK, TEAM]].copy()
        out["games_played"] = np.arange(len(games))
        for suffix, values in rolling.items():
            if last_season == season - 1:
                start = (CARRYOVER_WEIGHT * endings[suffix]
                         + (1 - CARRYOVER_WEIGHT) * prior_mean)
            else:
                start = prior_mean
            values = values.copy()
            values.iloc[0] = start
            for stat, name in FEATURE_NAMES.items():
                out[f"{name}{suffix}"] = values[stat]
        frames.append(out)

        ending = {"": games[GAME_STATS].mean()}
        for span in EWMA_SPANS:
            ending[f"_ewm{span}"] = games[GAME_STATS].ewm(span=span).mean().iloc[-1]
        previous[team] = (season, ending)

    return pd.concat(frames, ignore_index=True)


def completed_games(schedules):
    games = standardize_teams(schedules, ["home_team", "away_team"])
    return games.dropna(subset=TARGET_COLUMNS).reset_index(drop=True)


def build_dataset(schedules, pbp, warmup_schedules, warmup_pbp):
    games = completed_games(schedules)
    games["is_neutral"] = (games["location"] == "Neutral").astype(int)
    games = clean_weather(use_game_reports(games, pbp))
    games[TARGET_COLUMNS] = games[TARGET_COLUMNS].astype(int)

    baseline = team_game_stats(
        warmup_pbp, completed_games(warmup_schedules))[GAME_STATS].mean()
    features = pregame_features(team_game_stats(pbp, games), baseline)
    features = features.drop(columns=[SEASON, WEEK])

    dataset = games[CONTEXT_COLUMNS + TARGET_COLUMNS]
    for side in ("home", "away"):
        renamed = features.rename(columns={
            column: f"{side}_{column}"
            for column in features.columns if column != GAME_ID
        })
        dataset = dataset.merge(
            renamed, on=[GAME_ID, f"{side}_team"], how="left",
            validate="one_to_one")

    # Targets last, for readability.
    dataset = dataset[[c for c in dataset.columns if c not in TARGET_COLUMNS]
                      + TARGET_COLUMNS]
    missing = dataset.columns[dataset.isna().any()].tolist()
    if missing:
        raise ValueError(f"unexpected missing values in: {missing}")
    return dataset.sort_values([SEASON, WEEK, "gameday", GAME_ID]).reset_index(
        drop=True)


def main():
    dataset = build_dataset(
        pd.read_parquet(RAW_DIR / "schedules.parquet"),
        pd.read_parquet(RAW_DIR / "pbp.parquet", columns=PBP_COLUMNS),
        pd.read_parquet(RAW_DIR / "schedules_warmup.parquet"),
        pd.read_parquet(RAW_DIR / "pbp_warmup.parquet", columns=PBP_COLUMNS),
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(OUTPUT, index=False)
    print(f"{len(dataset):,} games x {dataset.shape[1]} columns -> {OUTPUT}")
    print(f"weather imputed: {dataset['weather_imputed'].sum()} games")


if __name__ == "__main__":
    main()

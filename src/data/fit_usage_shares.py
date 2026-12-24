"""Who gets the ball: each player's share of his team's targets and carries.

Pulls weekly player statistics, then works out for every quarterback, back,
receiver and tight end what share of his team's targets and carries he had in the
games he played, overall and inside the 20, with recent seasons counting more. A
rookie or backup with little history gets the average share for his place on the
depth chart instead. Also measures how team totals, single plays and shares vary
from game to game.

The simulator uses this only to hand out statistics after a score is known, so it
cannot affect a prediction. Averages and spreads are fitted through 2023; each
player's own shares run to the last season in the data, where forecasts start.

Usage (from the repo root, after fetch_nfl_data.py):
    python src/data/fit_usage_shares.py [--through-season 2025] [--refresh]

Writes data/processed/player_usage_shares.json.
"""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data.constants import SEASONS, TEAM_MAP
from src.sim.models import POSITION_GROUPS

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
WEEKLY = RAW / "player_stats_weekly.parquet"
OUTPUT = ROOT / "data" / "processed" / "player_usage_shares.json"

FITTED_THROUGH = 2023  # league averages; the test seasons stay out of them
GROUPS = ("QB", "RB", "WR", "TE")
DEPTH = {"QB": 2, "RB": 4, "WR": 6, "TE": 3}  # depth chart places worth a share
SEASON_DECAY = 0.5  # weight of a season against the one after it
RED_ZONE = 20  # yards from the goal line
KINDS = {"target": "targets", "carry": "carries"}
GAME = ["season", "week", "team"]


def load_weekly(refresh=False) -> pd.DataFrame:
    """Regular-season player games, current team codes, no filler rows."""
    if refresh or not WEEKLY.exists():
        import nflreadpy
        frame = nflreadpy.load_player_stats(SEASONS, summary_level="week").to_pandas()
        frame.to_parquet(WEEKLY, index=False)
    frame = pd.read_parquet(WEEKLY)
    frame = frame[(frame["season_type"] == "REG") & frame["player_id"].notna()
                  & (frame["player_id"] != "") & frame["team"].notna()]
    return frame.assign(
        team=frame["team"].replace(TEAM_MAP),
        group=frame["position"].map(lambda p: POSITION_GROUPS.get(p, p)))


def red_zone_plays(through) -> pd.DataFrame:
    """Targets and carries inside the 20, one row per player game."""
    plays = pd.read_parquet(RAW / "pbp.parquet", columns=[
        "season", "week", "season_type", "posteam", "yardline_100", "play_type",
        "two_point_attempt", "receiver_player_id", "rusher_player_id"])
    plays = plays[(plays["season_type"] == "REG") & (plays["season"] <= through)
                  & (plays["yardline_100"] <= RED_ZONE) & (plays["two_point_attempt"] != 1)]
    parts = []
    for name, column, kind in (("rz_targets", "receiver_player_id", "pass"),
                               ("rz_carries", "rusher_player_id", "run")):
        rows = plays[(plays["play_type"] == kind) & plays[column].notna()]
        parts.append(rows.groupby(["season", "week", "posteam", column]).size()
                     .rename_axis([*GAME, "player_id"]).rename(name))
    out = pd.concat(parts, axis=1).fillna(0).reset_index()
    return out.assign(team=out["team"].replace(TEAM_MAP))


def player_games(weekly, red_zone) -> pd.DataFrame:
    """Ball carriers' games, with their team's totals in columns ``team_*``."""
    rows = weekly.merge(red_zone, on=[*GAME, "player_id"], how="left")
    counts = [*KINDS.values(), "rz_targets", "rz_carries"]
    rows[["rz_targets", "rz_carries"]] = rows[["rz_targets", "rz_carries"]].fillna(0)
    totals = rows.groupby(GAME)[counts].transform("sum")
    rows[[f"team_{c}" for c in counts]] = totals
    # Special teamers and healthy scratches of these positions have no offense.
    rows = rows[rows["group"].isin(GROUPS)]
    return rows


def shares(rows, by, weight=1.0) -> pd.DataFrame:
    """Weighted share of the team's targets and carries for each of ``by``."""
    out = {}
    for kind, column in KINDS.items():
        for prefix, name in (("", f"{kind}_share"), ("rz_", f"red_zone_{kind}_share")):
            own = (rows[prefix + column] * weight).groupby([rows[c] for c in by]).sum()
            team = (rows[f"team_{prefix}{column}"] * weight).groupby(
                [rows[c] for c in by]).sum()
            out[name] = (own / team.where(team > 0)).fillna(0.0)
    return pd.DataFrame(out)


def fit_players(rows, through) -> dict:
    """player_id -> his shares, how many games they rest on and the last season."""
    rows = rows[rows["season"].between(through - 2, through)]
    weight = SEASON_DECAY ** (through - rows["season"])
    table = shares(rows, ["player_id"], weight)
    table["games"] = weight.groupby(rows["player_id"]).sum()
    info = rows.sort_values(["season", "week"]).groupby("player_id").agg(
        name=("player_display_name", "last"), group=("group", "last"),
        last_season=("season", "max"))
    table = table.join(info)
    return {player: {"name": row["name"], "group": row["group"],
                     "target_share": round(row["target_share"], 4),
                     "carry_share": round(row["carry_share"], 4),
                     "red_zone_share": {"target": round(row["red_zone_target_share"], 4),
                                        "carry": round(row["red_zone_carry_share"], 4)},
                     "games": round(row["games"], 2),
                     "last_season": int(row["last_season"])}
            for player, row in table.to_dict("index").items()}


def fit_defaults(rows) -> dict:
    """group -> shares of the first, second, ... man on the depth chart.

    The order is by snaps that season, which is what the simulator ranks players by.
    """
    from src.sim.fit_event_models import load_raw, snaps_with_ids
    tables = load_raw(through=FITTED_THROUGH)
    snaps = snaps_with_ids(tables["snap_counts"], tables["rosters_weekly"])
    played = snaps.groupby(["season", "team", "gsis_id"])["offense_pct"].mean().rename(
        "snaps").rename_axis(["season", "team", "player_id"]).reset_index()
    rows = rows.merge(played, on=["season", "team", "player_id"])
    order = rows.drop_duplicates(["season", "team", "player_id"]).sort_values(
        "snaps", ascending=False)
    order = order.assign(depth=order.groupby(["season", "team", "group"]).cumcount())
    rows = rows.merge(order[["season", "team", "player_id", "depth"]],
                      on=["season", "team", "player_id"])
    table = shares(rows, ["group", "depth"])
    return {group: [{
        "target_share": round(float(table.at[(group, d), "target_share"]), 4),
        "carry_share": round(float(table.at[(group, d), "carry_share"]), 4),
        "red_zone_share": {kind: round(float(
            table.at[(group, d), f"red_zone_{kind}_share"]), 4) for kind in KINDS}}
        for d in range(DEPTH[group])] for group in GROUPS}


def concentration(rows, kind) -> float:
    """How steady shares are from game to game (higher is steadier).

    A share that never changed would still give uneven counts by luck alone. This
    is the Dirichlet concentration that explains the variance beyond that.
    """
    column = KINDS[kind]
    use = rows[rows[f"team_{column}"] >= 15]
    seen = use[column] / use[f"team_{column}"]
    keys = [use["season"], use["player_id"]]
    games = seen.groupby(keys).transform("size")
    mean = seen.groupby(keys).transform("mean")
    use, seen = use[(games >= 8) & (mean > 0.1)], seen[(games >= 8) & (mean > 0.1)]
    games, mean = games[use.index], mean[use.index]
    variance = ((seen - mean) ** 2 * games / (games - 1)).mean()
    luck = (mean * (1 - mean) / use[f"team_{column}"]).mean()
    return float((mean * (1 - mean)).mean() / max(variance - luck, 1e-4) - 1)


def _line(x, y) -> dict:
    """y from x: intercept, slopes and the spread around them."""
    design = np.column_stack([np.ones(len(y)), *x])
    fitted = np.linalg.lstsq(design, y, rcond=None)[0]
    return {"weights": [float(w) for w in fitted],
            "sd": float(np.std(y - design @ fitted))}


def fit_league(weekly) -> dict:
    """Team totals, scoring habits and the spread of single plays."""
    team = weekly.groupby(GAME)[[
        "attempts", "completions", "passing_yards", "carries", "rushing_yards",
        "passing_tds", "rushing_tds", "passing_interceptions", "fumbles_lost_total",
        "fg_made", "fg_att", "pat_made", "pat_att", "passing_2pt_conversions",
        "rushing_2pt_conversions", "def_safeties", "def_tds",
        "special_teams_tds"]].sum().astype(float)
    total = team.sum()
    touchdowns = total["passing_tds"] + total["rushing_tds"]
    # Defensive and return touchdowns earn extra points too.
    every = touchdowns + total["def_tds"] + total["special_teams_tds"]
    two = total["passing_2pt_conversions"] + total["rushing_2pt_conversions"]
    plays = pd.read_parquet(RAW / "pbp.parquet", columns=[
        "season", "season_type", "receiving_yards", "rushing_yards", "complete_pass",
        "play_type", "pass_touchdown", "rush_touchdown", "yards_gained",
        "field_goal_result", "kick_distance"])
    plays = plays[(plays["season_type"] == "REG") & (plays["season"] <= FITTED_THROUGH)]
    catch = plays.loc[plays["complete_pass"] == 1, "receiving_yards"].dropna().clip(lower=0)
    run = plays.loc[plays["play_type"] == "run", "rushing_yards"].dropna().clip(lower=0)

    def quantiles(values):
        return np.quantile(values, np.linspace(0, 1, 21)).round(1).tolist()
    return {
        "pass_yards": float(team["passing_yards"].mean()),
        "rush_yards": float(team["rushing_yards"].mean()),
        "attempts": _line([team["passing_yards"]], team["attempts"]),
        "completions": _line([team["passing_yards"], team["attempts"]], team["completions"]),
        "carries": _line([team["rushing_yards"]], team["carries"]),
        "targets_per_attempt": float(weekly["targets"].sum() / total["attempts"]),
        "pass_td_share": float(total["passing_tds"] / touchdowns),
        "touchdowns": float(every / len(team)),
        "field_goals": float(total["fg_made"] / len(team)),
        "safeties": float(total["def_safeties"] / len(team)),
        "extra_point": float(total["pat_made"] / every),
        "two_points": float(two / every),
        "two_point_pass_share": float(total["passing_2pt_conversions"] / two),
        "field_goal_rate": float(total["fg_made"] / total["fg_att"]),
        "interception_share": float(total["passing_interceptions"] / (
            total["passing_interceptions"] + total["fumbles_lost_total"])),
        # Gamma shapes: how unlike each other single catches and runs are.
        "catch_shape": float((catch.mean() / catch.std()) ** 2),
        "run_shape": float((run.mean() / run.std()) ** 2),
        "pass_td_yards": quantiles(
            plays.loc[plays["pass_touchdown"] == 1, "yards_gained"].clip(lower=1)),
        "rush_td_yards": quantiles(
            plays.loc[(plays["rush_touchdown"] == 1), "yards_gained"].clip(lower=1)),
        "field_goal_yards": quantiles(
            plays.loc[plays["field_goal_result"] == "made", "kick_distance"].dropna()),
    }


def fit_positions(weekly) -> dict:
    """group -> catches per target, yards per catch and yards per carry."""
    rows = weekly[weekly["group"].isin(GROUPS)]
    total = rows.groupby("group")[["targets", "receptions", "receiving_yards",
                                   "carries", "rushing_yards"]].sum()
    return {g: {"catch_rate": float(t.receptions / t.targets),
                "yards_per_catch": float(t.receiving_yards / t.receptions),
                "yards_per_carry": float(t.rushing_yards / t.carries)}
            for g, t in total.iterrows()}


def build(through=SEASONS[-1], refresh=False) -> dict:
    weekly = load_weekly(refresh)
    rows = player_games(weekly[weekly["season"] <= through], red_zone_plays(through))
    early = min(FITTED_THROUGH, through)
    fitting, fitting_rows = (t[t["season"] <= early] for t in (weekly, rows))
    return {
        "through_season": through, "league_fitted_through": early,
        "league": {**fit_league(fitting),
                   "target_concentration": concentration(fitting_rows, "target"),
                   "carry_concentration": concentration(fitting_rows, "carry")},
        "positions": fit_positions(fitting),
        "defaults": fit_defaults(fitting_rows),
        "players": fit_players(rows, through),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--through-season", type=int, default=SEASONS[-1])
    parser.add_argument("--refresh", action="store_true",
                        help="download the weekly statistics again")
    args = parser.parse_args(argv)
    result = build(args.through_season, args.refresh)
    OUTPUT.write_text(json.dumps(result), encoding="utf-8")
    top = sorted(result["players"].values(), key=lambda p: -p["target_share"])
    print("Top target shares: " + ", ".join(
        f"{p['name']} {p['target_share']:.0%}" for p in top if p["games"] >= 8)[:200])
    print(f"{len(result['players']):,} players -> {OUTPUT}")


if __name__ == "__main__":
    main()

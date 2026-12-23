"""Fit the injury, trade, retirement and draft models from nflverse history.

Writes data/processed/event_params.json, which the event engine loads.
Injury lengths are in calendar weeks (byes included), the unit the simulator
counts in. ``DB`` parameters pool cornerbacks and safeties.

Usage (from the repo root, after fetch_nfl_data.py):
    python src/sim/fit_event_models.py [--through-season 2025]

``--through-season`` ignores everything later, so a backtest that starts in
2019 can be fitted on data through 2018 only.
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
from src.data.rookie_impact import (
    DRAFT_TEAM_MAP, capital_bucket, rookie_seasons, with_warmup)
from src.sim.engine import QUESTIONABLE_PLAYS
from src.sim.positions import POSITIONS, position_bucket

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
ARCHETYPES = ROOT / "data" / "org_archetypes.csv"
OUTPUT = ROOT / "data" / "processed" / "event_params.json"

# "DB" is a pooled entry for players not labelled cornerback or safety.
POOLS = {b: (b,) for b in POSITIONS} | {"DB": ("CB", "S")}

# Injuries. The practice values cannot be measured from weekly data.
PRACTICE_FRACTION = 0.12  # practice-day rate as a share of the game-day rate
PRACTICE_TIERS = [0.80, 0.15, 0.05]  # tiers 1, 2, 3 for a practice injury
PRACTICE_DAYS_PER_WEEK = 2
QUESTIONABLE_SHARE = 0.5  # share of practice knocks first listed Questionable
UNCENSORED_GAMES = 7  # games needed after an onset to see how long it lasts

WORKLOAD_EDGES = [-0.01, 0.2, 0.4, 0.6, 0.8, 1.01]
AGE_EDGES = [0, 23, 26, 29, 32, 99]
AGE_POINTS = [22.5, 25, 28, 31, 34]
TRADE_LOAD_EDGES = [-0.01, 0.25, 0.6, 9.0]
ESTABLISHED = 0.25  # season snap share that marks a player as established
TRADE_WEEKS = 8
RECENT_SEASONS = 5


def load_raw(raw_dir=RAW_DIR, through=SEASONS[-1]) -> dict:
    """Read the raw tables, current team codes, nothing after ``through``."""
    names = ["rosters_weekly", "snap_counts", "injuries", "trades",
             "contracts", "schedules"]
    tables = {n: pd.read_parquet(Path(raw_dir) / f"{n}.parquet") for n in names}
    for name in ("rosters_weekly", "snap_counts", "injuries"):
        tables[name]["team"] = tables[name]["team"].replace(TEAM_MAP)
    for name in ("rosters_weekly", "snap_counts", "injuries", "trades", "schedules"):
        tables[name] = tables[name][tables[name]["season"] <= through]
    tables["contracts"] = tables["contracts"][
        tables["contracts"]["year_signed"] <= through]
    return tables


def player_seasons(rosters: pd.DataFrame) -> pd.DataFrame:
    """One row per player and season: position bucket, age, whether they left."""
    info = (rosters.dropna(subset=["gsis_id"]).sort_values(["season", "week"])
            .groupby(["gsis_id", "season"], as_index=False)
            .agg(position=("position", "last"),
                 depth=("depth_chart_position", "last"),
                 birth=("birth_date", "last")))
    info = info[info["position"].notna()]
    info["bucket"] = [position_bucket(p, d)
                      for p, d in zip(info["position"], info["depth"])]
    born = pd.to_datetime(info["birth"], errors="coerce").dt.year
    info["age"] = info["season"] - born
    info["exit"] = info["season"] == info.groupby("gsis_id")["season"].transform("max")
    return info


def snaps_with_ids(snaps: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """Regular-season appearances with the roster ID and a workload share."""
    ids = (rosters[["pfr_id", "gsis_id"]].dropna()
           .drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"])
    snaps = snaps[snaps["game_type"] == "REG"].copy()
    snaps["gsis_id"] = snaps["pfr_player_id"].map(ids)
    played = snaps[["offense_snaps", "defense_snaps", "st_snaps"]].sum(axis=1) > 0
    snaps = snaps[played & snaps["gsis_id"].notna()]
    share = snaps[["offense_pct", "defense_pct"]].max(axis=1)
    specialist = snaps["position"].isin(["K", "P", "LS"])
    snaps["share"] = share.where(~specialist, snaps["st_pct"])
    return snaps


def season_loads(snaps: pd.DataFrame) -> pd.Series:
    """Mean share of each season's games on the field, by (player, season)."""
    games = snaps.groupby("season")["week"].nunique() - 1  # less the bye
    totals = snaps.groupby(["gsis_id", "season"])["share"].sum()
    return (totals / games.reindex(totals.index.get_level_values("season"))
            .to_numpy()).clip(upper=1)


def injury_exposures(rosters, snaps, injuries) -> pd.DataFrame:
    """One row per regular-season game played, and what happened next.

    An onset is a game played followed by a team game missed while on a
    reserve list or listed Out or Doubtful. The injury report alone would miss
    injured-reserve players, who drop off it.
    """
    rosters = rosters[rosters["game_type"] == "REG"]
    injuries = injuries[injuries["game_type"] == "REG"].astype(
        {"season": int, "week": int})

    def keys(frame):
        return set(zip(frame["gsis_id"], frame["season"], frame["week"]))

    reserve = keys(rosters[rosters["status"] == "RES"])
    ruled_out = keys(injuries[injuries["report_status"].isin(["Out", "Doubtful"])])
    still_hurt = (reserve | ruled_out
                  | keys(rosters[rosters["status"] == "INA"])
                  | keys(injuries[injuries["report_status"] == "Questionable"]))
    team_weeks = (snaps.groupby(["season", "team"])["week"]
                  .apply(lambda w: sorted(w.unique())).to_dict())
    share_of = dict(zip(zip(snaps["gsis_id"], snaps["season"], snaps["week"]),
                        snaps["share"]))

    rows = []
    for (player, season, team), games in snaps.groupby(["gsis_id", "season", "team"]):
        weeks = team_weeks[(season, team)]
        appeared = set(games["week"])
        earlier: list[float] = []
        for n, week in enumerate(weeks[:-1]):
            if week not in appeared:
                continue
            # Workload comes from earlier games: an injury cuts its own game short.
            workload = float(np.mean(earlier[-4:])) if earlier else np.nan
            earlier.append(share_of[(player, season, week)])
            following = (player, season, weeks[n + 1])
            onset = following not in share_of and (
                following in reserve or following in ruled_out)
            missed, last_missed = 0, week
            if onset:
                for later in weeks[n + 1:]:
                    key = (player, season, later)
                    if key in share_of or key not in still_hurt:
                        break
                    missed, last_missed = missed + 1, later
            remaining = len(weeks) - n - 1
            season_ending = (missed == remaining
                             and (player, season, weeks[-1]) in reserve)
            rows.append((player, season, workload, onset, missed,
                         last_missed - week, season_ending, remaining))
    return pd.DataFrame(rows, columns=[
        "gsis_id", "season", "workload", "onset", "missed", "weeks_out",
        "season_ending", "remaining"])


def calibrate_game_tiers(overall, practice=PRACTICE_TIERS,
                         fraction=PRACTICE_FRACTION) -> list[float]:
    """Game-day tier mix such that games plus practices match history."""
    days = PRACTICE_DAYS_PER_WEEK * fraction
    practice_weight = days / (1 + days)
    game = (np.array(overall) - practice_weight * np.array(practice)).clip(0)
    return (game / game.sum()).tolist()


def _relative(values: pd.Series, groups: pd.Series, count: int) -> list[float]:
    """Each group's mean relative to the overall mean, groups coded 0..count-1."""
    means = values.groupby(groups).mean().reindex(range(count))
    return (means / values.mean()).fillna(1.0).tolist()


def fit_injuries(exposures, info) -> dict:
    """Position base rates with smooth workload and age multipliers."""
    data = exposures.merge(
        info[["gsis_id", "season", "bucket", "age"]], on=["gsis_id", "season"])
    data["onset"] = data["onset"].astype(float)

    workload_band = pd.cut(data["workload"], WORKLOAD_EDGES, labels=False)
    age_band = pd.cut(data["age"], AGE_EDGES, labels=False)
    workload = _relative(data["onset"], workload_band, 5)
    age = _relative(data["onset"], age_band, 5)
    # Older survivors are a filtered group; do not let risk fall with age.
    age = np.maximum.accumulate(age).tolist()

    weight = (np.array(workload)[workload_band.fillna(2).astype(int)]
              * np.array(age)[age_band.fillna(1).astype(int)])
    totals = data.assign(weight=weight).groupby("bucket")[["onset", "weight"]].sum()
    base = {}
    for bucket, members in POOLS.items():
        rows = totals.reindex(list(members)).sum()
        base[bucket] = float(rows["onset"] / rows["weight"]) if rows["weight"] else float(
            data["onset"].mean())

    observed = data[(data["onset"] == 1) & (data["remaining"] >= UNCENSORED_GAMES)]
    tier = np.select(
        [observed["season_ending"], observed["weeks_out"] <= 2], [3, 1], 2)
    observed = observed.assign(tier=tier)

    def mix(frame):
        return frame["tier"].value_counts(normalize=True).reindex(
            [1, 2, 3], fill_value=0).tolist()

    everyone = mix(observed)
    tiers = {}
    # What the practice injuries that cost games look like, Questionable ones
    # that are later ruled out included.
    out_directly = 1 - QUESTIONABLE_SHARE
    ruled_out_later = QUESTIONABLE_SHARE * (1 - QUESTIONABLE_PLAYS)
    practice = ((out_directly * np.array(PRACTICE_TIERS)
                 + ruled_out_later * np.array([1.0, 0.0, 0.0]))
                / (out_directly + ruled_out_later))
    for bucket, members in POOLS.items():
        rows = observed[observed["bucket"].isin(members)]
        overall = mix(rows) if len(rows) >= 100 else everyone
        tiers[bucket] = calibrate_game_tiers(overall, practice=practice)

    durations = {}
    for level in (1, 2):
        counts = observed.loc[observed["tier"] == level, "weeks_out"].value_counts(
            normalize=True).sort_index()
        durations[str(level)] = {str(int(k)): float(v) for k, v in counts.items()}

    return {
        "practice_fraction": PRACTICE_FRACTION,
        "practice_days_per_week": PRACTICE_DAYS_PER_WEEK,
        "base_rate": base,
        "questionable_share": QUESTIONABLE_SHARE,
        "questionable_miss": 1 - QUESTIONABLE_PLAYS,
        "workload_points": [0.1, 0.3, 0.5, 0.7, 0.9],
        "workload_multiplier": workload,
        "age_points": AGE_POINTS,
        "age_multiplier": age,
        "tier_probs_game": tiers,
        "tier_probs_practice": PRACTICE_TIERS,
        "durations": durations,
        "games_observed": int(len(data)),
        "onsets_observed": int(data["onset"].sum()),
    }


def game_results(schedules: pd.DataFrame) -> pd.DataFrame:
    games = schedules[(schedules["game_type"] == "REG")
                      & schedules["home_score"].notna()]
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        margin = games[f"{side}_score"] - games[f"{other}_score"]
        sides.append(pd.DataFrame({
            "season": games["season"], "week": games["week"],
            "day": pd.to_datetime(games["gameday"]),
            "team": games[f"{side}_team"].replace(TEAM_MAP),
            "result": (margin > 0) + 0.5 * (margin == 0),
        }))
    return pd.concat(sides, ignore_index=True)


def _relative_risk(selected: np.ndarray, everyone: np.ndarray) -> float:
    """How much likelier a trade is with a trait than without it."""
    a, b = float(np.mean(selected)), float(np.mean(everyone))
    if not (0 < a < 1 and 0 < b < 1):
        return 1.0
    return (a / b) / ((1 - a) / (1 - b))


def _years_left(players: pd.DataFrame, contracts: pd.DataFrame) -> pd.Series:
    """Years left on the latest contract signed by each player's season."""
    deals = contracts.dropna(subset=["gsis_id", "year_signed", "years"])
    deals = deals[(deals["year_signed"] > 0) & (deals["years"] > 0)]
    joined = players.reset_index().merge(
        deals[["gsis_id", "year_signed", "years"]], on="gsis_id")
    joined = joined[joined["year_signed"] <= joined["season"]]
    latest = joined.sort_values("year_signed").groupby("index").tail(1)
    return latest.set_index("index").eval("year_signed + years - season")


def fit_trades(tables, info, loads, archetypes, through) -> dict:
    """Trade volume by week, and what makes a team or player more likely."""
    trades = tables["trades"]
    trades = trades[trades["season"] >= SEASONS[0]].copy()
    trades["day"] = pd.to_datetime(trades["trade_date"])
    players = trades[trades["pick_season"].isna() & trades["pfr_id"].notna()
                     & (trades["pfr_id"] != "")].copy()
    for side in ("gave", "received"):
        players[side] = players[side].replace(DRAFT_TEAM_MAP)

    results = game_results(tables["schedules"])
    last_day = results.groupby(["season", "week"])["day"].max()
    first_day = results.groupby("season")["day"].min()
    upcoming = []  # the week whose games come next after the trade
    for row in players.itertuples():
        if row.season not in first_day.index or row.day < first_day[row.season]:
            upcoming.append(0)
        else:
            upcoming.append(int((last_day[row.season] < row.day).sum()) + 1)
    players["upcoming"] = upcoming
    deadline = np.where(players["season"] >= 2024, 10, 9)
    live = players[(players["upcoming"] >= 1) & (players["upcoming"] <= deadline)]

    # Sim week w is the Tuesday after week w's games; the last one is the rush.
    sim_week = (live["upcoming"] - 1).clip(1, TRADE_WEEKS)
    per_trade = live.assign(sim_week=sim_week).drop_duplicates("trade_id")
    recent = per_trade[per_trade["season"] > through - RECENT_SEASONS]
    seasons = recent["season"].nunique() or 1
    share = per_trade["sim_week"].value_counts(normalize=True).reindex(
        range(1, TRADE_WEEKS + 1), fill_value=0)

    def losing(season, team, before):
        rows = results[(results["season"] == season) & (results["team"] == team)
                       & (results["day"] < before)]
        return None if rows.empty else bool(rows["result"].mean() < 0.4)

    sellers = [losing(r.season, r.gave, r.day) for r in live.itertuples()]
    buyers = [losing(r.season, r.received, r.day) for r in live.itertuples()]
    ordered = results.sort_values("day")
    so_far = (ordered.groupby(["season", "team"])["result"].expanding().mean())
    base = (so_far[so_far.groupby(level=[0, 1]).cumcount() < TRADE_WEEKS] < 0.4)

    tier_of = {(r.team, s): r.gm_aggressiveness_tier
               for r in archetypes.itertuples(index=False)
               for s in range(r.season_start, r.season_end + 1) if s <= through}
    involved = [tier_of.get((team, r.season))
                for r in per_trade.itertuples() for team in (r.gave, r.received)]
    per_tier = (pd.Series(involved).value_counts().reindex([1, 2, 3], fill_value=0)
                / pd.Series(list(tier_of.values())).value_counts().reindex([1, 2, 3]))
    per_tier = (per_tier / per_tier.mean()).fillna(1.0).clip(lower=0.1)

    rosters = tables["rosters_weekly"]
    rostered = rosters[(rosters["game_type"] == "REG") & (rosters["week"] <= TRADE_WEEKS)
                       & rosters["status"].isin(["ACT", "INA"])]
    everyone = rostered[["season", "gsis_id"]].dropna().drop_duplicates()
    everyone = everyone.reset_index(drop=True)
    ids = (rosters[["pfr_id", "gsis_id"]].dropna()
           .drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"])
    traded = live.assign(gsis_id=live["pfr_id"].map(ids))[["season", "gsis_id"]]
    traded = traded.dropna().reset_index(drop=True)

    def traits(frame):
        previous = loads.reindex(pd.MultiIndex.from_arrays(
            [frame["gsis_id"], frame["season"] - 1])).fillna(0).to_numpy()
        bucket = frame.merge(info[["gsis_id", "season", "bucket"]],
                             on=["gsis_id", "season"], how="left")["bucket"]
        band = pd.cut(previous, TRADE_LOAD_EDGES, labels=False)
        return bucket, pd.Series(band), _years_left(frame, tables["contracts"]) <= 1

    traded_bucket, traded_band, traded_final = traits(traded)
    all_bucket, all_band, all_final = traits(everyone)

    def by_group(selected, population, groups):
        ratio = (selected.value_counts(normalize=True).reindex(groups, fill_value=0)
                 / population.value_counts(normalize=True).reindex(groups))
        return ratio.fillna(1.0).clip(lower=0.05).tolist()

    positions = dict(zip(
        POSITIONS, by_group(traded_bucket, all_bucket, list(POSITIONS))))
    pooled = ["CB", "S"]
    positions["DB"] = max(0.05, float(
        traded_bucket.isin(pooled).mean() / all_bucket.isin(pooled).mean()))

    return {
        "per_season": len(recent) / seasons,
        "week_share": share.tolist(),
        "seller_multiplier": _relative_risk(
            [s for s in sellers if s is not None], base),
        "losing_buyer_multiplier": _relative_risk(
            [b for b in buyers if b is not None], base),
        "expiring_multiplier": _relative_risk(traded_final, all_final),
        "aggressiveness_multiplier": {str(k): float(v) for k, v in per_tier.items()},
        "position_multiplier": positions,
        "load_edges": TRADE_LOAD_EDGES,
        "load_multiplier": by_group(traded_band, all_band, [0, 1, 2]),
        "trades_observed": int(len(per_trade)),
    }


def logistic_fit(x, y, iterations=50) -> list[float]:
    """Unpenalized [intercept, slope] of P(y=1 | x), by Newton's method."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    centre = x.mean()
    design = np.column_stack([np.ones_like(x), x - centre])
    beta = np.array([np.log(y.mean() / (1 - y.mean())), 0.0])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-design @ beta))
        hessian = design.T @ (design * (p * (1 - p))[:, None])
        step = np.linalg.solve(hessian, design.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return [float(beta[0] - beta[1] * centre), float(beta[1])]


def fit_retirements(tables, info, loads, through) -> dict:
    """Logistic P(leave the league after a season | age) for each position.

    Fitted on players who had already been established, because most departures
    are young players being cut. A player counts as gone only if they are absent
    for the two following seasons.
    """
    data = info.copy()
    data["load"] = loads.reindex(pd.MultiIndex.from_frame(
        data[["gsis_id", "season"]])).fillna(0).to_numpy()
    data = data.sort_values(["gsis_id", "season"])
    established = data.groupby("gsis_id")["load"].cummax() >= ESTABLISHED
    data = data[established & data["age"].between(20, 46)
                & (data["season"] <= through - 2)]

    def fit(rows):
        return logistic_fit(rows["age"], rows["exit"])

    pooled = fit(data)
    curves = {}
    for bucket, members in POOLS.items():
        rows = data[data["bucket"].isin(members)]
        curve = fit(rows) if rows["exit"].sum() >= 10 else pooled
        curves[bucket] = curve if curve[1] > 0 else pooled

    rosters = tables["rosters_weekly"]
    ordered = rosters.dropna(subset=["gsis_id"]).sort_values(["season", "week"])
    midseason = ordered.groupby(["season", "gsis_id"])["status"].agg(
        lambda s: s.iloc[-1] == "RET" and s.isin(["ACT", "INA"]).any())
    # The RET status is only used from 2021.
    counts = midseason.groupby(level="season").sum()
    counts = counts[counts.index >= 2021]
    return {
        "curves": curves,
        "midseason_per_season": float(counts.mean()) if len(counts) else 2.0,
        "player_seasons_observed": int(len(data)),
    }


def fit_draft(picks, snaps, info, through) -> dict:
    """Picks per round, position mix, ages and rookie-year snap shares."""
    history = rookie_seasons(picks[picks["season"] <= through],
                             snaps[snaps["season"] <= through])
    listed = info.sort_values("season").drop_duplicates("gsis_id").set_index("gsis_id")
    bucket = history["gsis_id"].map(listed["bucket"])
    fallback = [position_bucket(p) for p in history["position"]]
    history["bucket"] = bucket.fillna(pd.Series(fallback, index=history.index))
    history["capital"] = [capital_bucket(r, p)
                          for r, p in zip(history["round"], history["pick"])]

    window = history[history["season"] >= SEASONS[0]]
    per_round = window.groupby(["season", "round"]).size().unstack(fill_value=0)
    positions = {}
    for round_, rows in window.groupby("round"):
        counts = rows["bucket"].value_counts(normalize=True)
        positions[str(int(round_))] = {
            b: float(counts.get(b, 0)) for b in POSITIONS}
    ages = window["age"].dropna().astype(int).value_counts(normalize=True)
    specialists = window.loc[window["position"].isin(["K", "P", "LS"]),
                             "position"].value_counts(normalize=True).sort_index()
    shares = {
        capital: [round(float(v), 3) for v in
                  np.quantile(rows["snap_share"], np.linspace(0, 1, 41))]
        for capital, rows in history.groupby("capital")
    }
    return {
        "picks_per_round": {
            str(int(r)): [int(n) for n in per_round[r]] for r in per_round.columns},
        "position_by_round": positions,
        "specialist_mix": {str(k): float(v) for k, v in specialists.items()},
        "age_distribution": {str(int(a)): float(v) for a, v in ages.sort_index().items()},
        "share_quantiles": shares,
        "contract_years": 4,
        "picks_observed": int(len(window)),
    }


def fit(tables, picks, draft_snaps, archetypes, through) -> dict:
    info = player_seasons(tables["rosters_weekly"])
    snaps = snaps_with_ids(tables["snap_counts"], tables["rosters_weekly"])
    loads = season_loads(snaps)
    exposures = injury_exposures(
        tables["rosters_weekly"], snaps, tables["injuries"])
    return {
        "through_season": through,
        "injuries": fit_injuries(exposures, info),
        "trades": fit_trades(tables, info, loads, archetypes, through),
        "retirements": fit_retirements(tables, info, loads, through),
        "draft": fit_draft(picks, draft_snaps, info, through),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--through-season", type=int, default=SEASONS[-1])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.through_season < SEASONS[0] + 3:
        parser.error(f"--through-season must be at least {SEASONS[0] + 3}")

    params = fit(
        load_raw(through=args.through_season),
        with_warmup("draft_picks", "load_draft_picks"),
        with_warmup("snap_counts", "load_snap_counts"),
        pd.read_csv(ARCHETYPES), args.through_season)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(params, indent=1), encoding="utf-8")
    print(f"Fitted through {args.through_season} -> {args.output}")


if __name__ == "__main__":
    main()

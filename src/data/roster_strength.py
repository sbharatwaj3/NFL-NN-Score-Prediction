"""Who is available for each game, as known before kickoff.

One row per team per completed game:

* ``qb_out``       1 when someone other than the team's usual starter starts.
* ``qb_delta``     today's starter's passing value minus the usual starter's, in
                   EPA per dropback (0 when the usual starter plays).
* ``off_missing``  share of the best non-quarterback offence that is unavailable.
* ``def_missing``  the same for the defence.
* ``qb_value``     how good today's starting quarterback looks (player_value.py).
* ``skill_value``, ``line_value``, ``front_value``, ``secondary_value``
                   the same, averaged over the best lineup available today.

A player's value going into a game blends his preseason outlook
(player_outlook.py) with how he has played in this season's earlier games.

Everything is known before kickoff. A player's importance and a quarterback's
value come from earlier games only; the roster status, the injury report and the
announced starting quarterback are published before the game. Snap counts of the
game itself are never used for its own row.

Usage (from the repo root, after clean_and_engineer.py, rookie_impact.py and
player_outlook.py):
    python src/data/roster_strength.py
"""

import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data.clean_and_engineer import completed_games
from src.data.constants import GAME_ID, SEASON, TEAM, TEAM_MAP, WEEK
from src.data.player_outlook import GAMES, OUTLOOK
from src.sim.models import (IMPACT_PRIOR_GAMES, POSITION_GROUPS, UNKNOWN_VALUE,
                            lineup_missing, lineup_values, value_estimate)
from src.sim.seeder import (RAW, UNDRAFTED_IMPACT, UNKNOWN_VETERAN_IMPACT,
                            _rookie_impacts, _snap_table, snap_impact)

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
OUTPUT = PROCESSED / "roster_strength.parquet"
QB_VALUES = PROCESSED / "qb_values.parquet"

RULED_OUT = ("Out", "Doubtful")
ON_ROSTER = ("ACT", "INA", "RES", "PUP", "NWT", "SUS", "EXE", "RSN", "RSR",
             "E01", "E14")
# 2015 statuses were filled in later: players who took snaps are listed as
# reserve, traded or cut. That season uses the injury report and past snaps.
BACKFILLED_SEASON = 2015
ABSENT_GAMES = 3
START_DECAY = 0.85  # per game, when deciding who the usual starter is
QB_PRIOR_DROPBACKS = 200
QB_PRIOR_VALUE = -0.05  # EPA per dropback assumed for an unknown quarterback
QB_GAME_DECAY = 0.97


def quarterback_values(passing: pd.DataFrame) -> dict:
    """(quarterback, season, week) -> value going into that week.

    ``passing`` has one row per quarterback per game: passer_id, season, week,
    dropbacks, epa. The value is a decayed mean over earlier games, shrunk
    toward ``QB_PRIOR_VALUE``. Look up other weeks with ``value_before``.
    """
    history = {}
    ordered = passing.sort_values(["passer_id", SEASON, WEEK])
    for passer, games in ordered.groupby("passer_id"):
        total = plays = 0.0
        dates, values = [], []
        for row in games.itertuples(index=False):
            total = QB_GAME_DECAY * total + row.epa
            plays = QB_GAME_DECAY * plays + row.dropbacks
            dates.append((row.season, row.week))
            values.append((total + QB_PRIOR_DROPBACKS * QB_PRIOR_VALUE)
                          / (plays + QB_PRIOR_DROPBACKS))
        history[passer] = dates, values
    return history


def value_before(history, passer, season, week) -> float:
    """The quarterback's value from games strictly before (season, week)."""
    dates, values = history.get(passer, ((), ()))
    earlier = sum(date < (season, week) for date in dates)
    return values[earlier - 1] if earlier else QB_PRIOR_VALUE


def quarterback_features(games, history, unavailable) -> pd.DataFrame:
    """qb_out and qb_delta per team per game.

    ``games`` has one row per team per game with ``qb_id``, the announced
    starter. The usual starter is whoever has the most recency-weighted starts
    this season. In a team's first game it is last season's, if he is still on
    the roster but unavailable, and otherwise today's starter.
    ``unavailable(season, week, team)`` gives those players' IDs.
    """
    rows, last_usual = [], {}
    ordered = games.sort_values([TEAM, SEASON, WEEK])
    for (team, season), played in ordered.groupby([TEAM, SEASON], sort=True):
        starts = defaultdict(float)
        for game in played.itertuples(index=False):
            if starts:
                usual = max(starts, key=starts.get)
            else:
                usual = last_usual.get(team)
                if usual not in unavailable(season, game.week, team):
                    usual = game.qb_id
            changed = usual != game.qb_id
            delta = (value_before(history, game.qb_id, season, game.week)
                     - value_before(history, usual, season, game.week)
                     ) if changed else 0.0
            rows.append((game.game_id, team, float(changed), delta))
            for passer in starts:
                starts[passer] *= START_DECAY
            starts[game.qb_id] += 1.0
        last_usual[team] = max(starts, key=starts.get)
    return pd.DataFrame(rows, columns=[GAME_ID, TEAM, "qb_out", "qb_delta"])


def with_pfr_ids(rosters) -> pd.DataFrame:
    """Fill in missing ``pfr_id``: an ID mapping, so any season may supply it."""
    ids = (rosters.dropna(subset=["gsis_id", "pfr_id"])
           .drop_duplicates("gsis_id").set_index("gsis_id")["pfr_id"])
    return rosters.assign(pfr_id=rosters["pfr_id"].fillna(rosters["gsis_id"].map(ids)))


def preseason_impacts(season, rows) -> pd.Series:
    """The rating the simulator starts each player from."""
    prior = rows["pfr_id"].map(snap_impact(_snap_table(season), season)["impact"])
    rookies = rows["gsis_id"].map(_rookie_impacts(season)).fillna(UNDRAFTED_IMPACT)
    fallback = rookies.where(rows["years_exp"].fillna(0) == 0, UNKNOWN_VETERAN_IMPACT)
    return prior.fillna(fallback)


def player_impacts(season, rosters, snaps) -> pd.DataFrame:
    """The season's roster rows with each player's impact going into the week.

    Impact is his mean share of snaps in the games he appeared in this season,
    blended with the figure the simulator starts him from: last season's share,
    or a projection from his draft slot.
    """
    rows = rosters[rosters[SEASON] == season].copy()
    prior = preseason_impacts(season, rows)

    played = snaps[snaps[SEASON] == season]
    share = played.pivot_table(index="pfr_player_id", columns=WEEK, values="share",
                               aggfunc="max")
    share = share.reindex(columns=range(1, int(rows[WEEK].max()) + 1))
    # Column w: totals over weeks before w.
    total = share.fillna(0).cumsum(axis=1).shift(1, axis=1).fillna(0)
    count = share.notna().cumsum(axis=1).shift(1, axis=1).fillna(0)

    def lookup(table):
        keys = pd.MultiIndex.from_arrays([rows["pfr_id"], rows[WEEK]])
        return table.stack().reindex(keys).fillna(0).to_numpy(float)

    rows["impact"] = ((lookup(total) + IMPACT_PRIOR_GAMES * prior.to_numpy(float))
                      / (lookup(count) + IMPACT_PRIOR_GAMES))
    return rows


def add_player_values(rows, outlook, played) -> pd.DataFrame:
    """Each roster row's ``value`` from the outlook and strictly earlier games.

    ``played`` is ``player_value.game_values``. Unknown players count as poor.
    """
    season = rows[SEASON].iloc[0]
    before = outlook[outlook[SEASON] == season].set_index("gsis_id")["expected"]
    played = played[played[SEASON] == season]
    played = played.assign(total=played["value"] * played["weight"])
    weeks = range(1, int(rows[WEEK].max()) + 1)
    sums = {}
    for name in ("total", "weight"):
        table = played.pivot_table(index="gsis_id", columns=WEEK, values=name,
                                   aggfunc="sum").reindex(columns=weeks).fillna(0)
        # Column w: totals over weeks before w.
        table = table.cumsum(axis=1).shift(1, axis=1).fillna(0)
        keys = pd.MultiIndex.from_arrays([rows["gsis_id"], rows[WEEK]])
        sums[name] = table.stack().reindex(keys).fillna(0).to_numpy(float)
    prior = rows["gsis_id"].map(before).fillna(UNKNOWN_VALUE).to_numpy(float)
    return rows.assign(value=value_estimate(prior, sums["total"], sums["weight"]))


def add_availability(rows, injuries, snaps) -> pd.DataFrame:
    """Keep players who belong to the team and mark who can play."""
    ruled_out = injuries[injuries["report_status"].isin(RULED_OUT)]
    out = set(zip(ruled_out[SEASON], ruled_out[WEEK], ruled_out["gsis_id"]))
    listed_out = np.array([key in out for key in
                           zip(rows[SEASON], rows[WEEK], rows["gsis_id"])], bool)
    if (rows[SEASON] == BACKFILLED_SEASON).all():
        rows = rows.assign(available=~listed_out)
        played = snaps[snaps[SEASON] == BACKFILLED_SEASON]
        weeks = played.groupby(TEAM)[WEEK].unique().map(sorted)
        seen = set(zip(played["pfr_player_id"], played[WEEK]))
        for index, player, team, week in zip(
                rows.index, rows["pfr_id"], rows[TEAM], rows[WEEK]):
            recent = [w for w in weeks[team] if w < week][-ABSENT_GAMES:]
            if len(recent) == ABSENT_GAMES and not any(
                    (player, w) in seen for w in recent):
                rows.at[index, "available"] = False
        return rows[rows["status"] != "DEV"]
    rows = rows.assign(available=(rows["status"] == "ACT") & ~listed_out)
    return rows[rows["status"].isin(ON_ROSTER)]


def team_games(schedules) -> pd.DataFrame:
    games = completed_games(schedules)
    return pd.concat([
        pd.DataFrame({GAME_ID: games[GAME_ID], SEASON: games[SEASON],
                      WEEK: games[WEEK], TEAM: games[f"{side}_team"],
                      "qb_id": games[f"{side}_qb_id"]})
        for side in ("home", "away")], ignore_index=True)


def passing_games(pbp, schedules) -> pd.DataFrame:
    """One row per quarterback per game: dropbacks and total EPA."""
    plays = pbp.dropna(subset=["passer_id", "qb_epa"])
    totals = plays.groupby([GAME_ID, "passer_id"])["qb_epa"].agg(
        dropbacks="size", epa="sum").reset_index()
    return totals.merge(schedules[[GAME_ID, SEASON, WEEK]], on=GAME_ID)


def build_roster_strength(schedules, rosters, injuries, snaps, passing, outlook,
                          played) -> pd.DataFrame:
    rosters = rosters.assign(**{TEAM: rosters[TEAM].replace(TEAM_MAP)})
    snaps = snaps.assign(
        **{TEAM: snaps[TEAM].replace(TEAM_MAP)},
        share=pd.concat([snaps["offense_pct"], snaps["defense_pct"],
                         snaps["st_pct"] * 0.5], axis=1).max(axis=1))
    # An ID mapping, not a statistic, so any season's row may supply it.
    ids = (rosters.dropna(subset=["gsis_id", "pfr_id"])
           .drop_duplicates("gsis_id").set_index("gsis_id")["pfr_id"])
    rosters["pfr_id"] = rosters["pfr_id"].fillna(rosters["gsis_id"].map(ids))
    rosters["group"] = rosters["position"].map(
        lambda p: POSITION_GROUPS.get(p, p))

    games = team_games(schedules)
    lineups, absent, values = {}, {}, {}
    starter = dict(zip(zip(games[SEASON], games[WEEK], games[TEAM]), games["qb_id"]))
    for season in sorted(games[SEASON].unique()):
        rows = add_availability(
            add_player_values(player_impacts(season, rosters, snaps), outlook, played),
            injuries, snaps)
        for (week, team), squad in rows.groupby([WEEK, TEAM]):
            key = season, week, team
            players = list(zip(squad["group"], squad["impact"], squad["available"]))
            lineups[key] = (lineup_missing(players, "offense"),
                            lineup_missing(players, "defense"))
            passer = squad.loc[squad["gsis_id"] == starter.get(key), "value"]
            values[key] = {
                "qb_value": passer.iloc[0] if len(passer) else UNKNOWN_VALUE,
                **lineup_values(zip(squad["group"], squad["impact"],
                                    squad["available"], squad["value"]))}
            absent[key] = set(squad.loc[~squad["available"], "gsis_id"].dropna())

    out = games.merge(quarterback_features(
        games, quarterback_values(passing),
        lambda *key: absent.get(key, set())), on=[GAME_ID, TEAM], validate="one_to_one")
    keys = list(zip(out[SEASON], out[WEEK], out[TEAM]))
    missing = [key for key in keys if key not in lineups]
    if missing:
        raise ValueError(f"no roster for {len(missing)} team games, e.g. {missing[:3]}")
    out["off_missing"] = [lineups[key][0] for key in keys]
    out["def_missing"] = [lineups[key][1] for key in keys]
    for name in ("qb_value", "skill_value", "line_value", "front_value",
                 "secondary_value"):
        out[name] = [values[key][name] for key in keys]
    if out.isna().any().any():
        raise ValueError("unexpected missing values")
    return out.drop(columns="qb_id").sort_values(
        [SEASON, WEEK, GAME_ID, TEAM]).reset_index(drop=True)


def load_inputs(raw=RAW) -> dict:
    schedules = pd.read_parquet(raw / "schedules.parquet")
    columns = [GAME_ID, "passer_id", "qb_epa"]
    pbp = pd.concat([pd.read_parquet(raw / f"{name}.parquet", columns=columns)
                     for name in ("pbp_warmup", "pbp")], ignore_index=True)
    dates = pd.concat([pd.read_parquet(raw / "schedules_warmup.parquet"), schedules],
                      ignore_index=True)
    return {
        "schedules": schedules,
        "rosters": pd.read_parquet(raw / "rosters_weekly.parquet", columns=[
            SEASON, WEEK, TEAM, "position", "status", "gsis_id", "pfr_id",
            "years_exp"]),
        "injuries": pd.read_parquet(raw / "injuries.parquet"),
        "snaps": pd.read_parquet(raw / "snap_counts.parquet"),
        "passing": passing_games(pbp, dates),
        "outlook": pd.read_parquet(OUTLOOK),
        "played": pd.read_parquet(GAMES),
    }


def main():
    inputs = load_inputs()
    table = build_roster_strength(**inputs)
    table.to_parquet(OUTPUT, index=False)
    # The simulator looks up each real quarterback's preseason value here.
    pd.DataFrame(
        [(passer, season, week, value)
         for passer, (dates, values) in quarterback_values(inputs["passing"]).items()
         for (season, week), value in zip(dates, values)],
        columns=["passer_id", SEASON, WEEK, "value_after"],
    ).to_parquet(QB_VALUES, index=False)
    print(f"{len(table):,} team games -> {OUTPUT}")
    print(table.groupby(SEASON)[["qb_out", "qb_delta", "off_missing",
                                 "def_missing"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()

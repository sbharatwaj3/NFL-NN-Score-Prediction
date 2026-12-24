"""Build a ``LeagueState`` from Phase 1 data, before or after a real season.

``seed_league`` gives the league as it stood before Week 1, from snap counts and
efficiency of earlier seasons, Week 1 rosters, coaches and contracts.
``seed_finished_season`` gives it as it stood after a season's last game, ready
for ``SeasonSimulator.run_offseason``, to forecast seasons with no data yet.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import clean_and_engineer as ce
from src.data.coach_h2h import final_pair_records
from src.data.constants import SEASONS, TEAM_MAP
from src.data.rookie_impact import capital_bucket
from src.sim.models import (DIVISIONS, POSITION_GROUPS, ROSTER_MINIMUMS,
                            ROSTER_SIZE, LeagueState, Player, Team,
                            starter_value)
from src.sim.schedule import load_real_schedule

def attach_careers(*args, **kwargs):
    # Here because development.py builds on modules that import this one.
    from src.sim.development import attach_careers as attach
    attach(*args, **kwargs)


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
ONFIELD = ROOT / "data" / "processed" / "onfield_team_week.parquet"
ROOKIE_PROJECTION = ROOT / "data" / "processed" / "rookie_impact_projection.parquet"
ARCHETYPES = ROOT / "data" / "org_archetypes.csv"

NEUTRAL_TIER = 2
# Mean absence of impactful players on reserve at Week 1, 2016-2023 (half of them
# never came back that season).
RESERVE_WEEKS = 12
FREE_AGENT_POOL = 300
UNDRAFTED_IMPACT, UNKNOWN_VETERAN_IMPACT = 0.05, 0.10
ROUND_DEFAULTS = (0.50, 0.35, 0.25, 0.18, 0.13, 0.09, 0.06)
# Per-game stats that the engine estimates from the points it simulates.
MODELLED_STATS = ("off_epa_per_play", "off_success_rate", "pass_epa_per_play",
                  "rush_epa_per_play", "turnovers_committed", "plays",
                  "pass_rate", "yards_per_play")


@lru_cache(maxsize=None)
def _read(path, columns=None):
    """Cached parquet read; callers must not modify the result."""
    return pd.read_parquet(path, columns=list(columns) if columns else None)


def _name_key(name):
    name = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(name).lower())
    return re.sub(r"[^a-z]", "", name)


def _group(position):
    return POSITION_GROUPS.get(position, position)


def snap_impact(snaps, season):
    """Impact per pfr_player_id from the season before ``season``.

    Mean share of snaps in the games he appeared in (special teams count half),
    scaled down when that was fewer than four games.
    """
    prior = snaps[(snaps["season"] == season - 1) & (snaps["game_type"] == "REG")]
    share = pd.concat([prior["offense_pct"], prior["defense_pct"],
                       prior["st_pct"] * 0.5], axis=1).max(axis=1)
    grouped = prior.assign(share=share).groupby("pfr_player_id").agg(
        share=("share", "mean"), games=("share", "size"),
        player=("player", "first"), position=("position", "first"))
    grouped["impact"] = (grouped["share"]
                         * np.minimum(1, grouped["games"] / 4)).clip(0, 1)
    return grouped


def _snap_table(season):
    frames = [_read(RAW / "snap_counts.parquet")]
    warmup = RAW / "snap_counts_rookie_warmup.parquet"  # 2013-14, if built
    if season - 1 < SEASONS[0] and warmup.exists():
        frames.append(_read(warmup))
    return pd.concat(frames, ignore_index=True)


def _rookie_impacts(season):
    """gsis_id -> projected rookie snap share from draft round and pick."""
    picks = _read(RAW / "draft_picks.parquet")
    picks = picks[(picks["season"] == season) & picks["gsis_id"].notna()]
    projection = {}
    if ROOKIE_PROJECTION.exists():
        table = _read(ROOKIE_PROJECTION)
        table = table[table["season"] == season]
        projection = dict(zip(table["capital_bucket"], table["proj_snap_share"]))
    return {
        row.gsis_id: float(projection.get(
            capital_bucket(row.round, row.pick),
            ROUND_DEFAULTS[min(row.round, len(ROUND_DEFAULTS)) - 1]))
        for row in picks.itertuples(index=False)}


def _contract_years(season):
    """(by gsis_id, by name for contracts with no ID) -> years left incl. this."""
    contracts = _read(RAW / "contracts.parquet",
                      ("player", "gsis_id", "year_signed", "years"))
    live = contracts[(contracts["year_signed"] > 0)
                     & (contracts["year_signed"] <= season)
                     & (contracts["year_signed"] + contracts["years"] > season)]
    live = live.assign(left=live["year_signed"] + live["years"] - season)
    live = live.sort_values(["year_signed", "left"], kind="mergesort")
    by_id = live.dropna(subset=["gsis_id"]).groupby("gsis_id")["left"].last()
    unnamed = live[live["gsis_id"].isna()]
    keys = unnamed["player"].map(_name_key)
    once = unnamed[~keys.duplicated(keep=False)]
    return by_id.to_dict(), dict(zip(once["player"].map(_name_key), once["left"]))


def _candidates(season, week="min"):
    """Roster rows (active, inactive or reserve), one per player.

    ``week`` is "min" for Week 1 or "max" for the last regular-season week.
    """
    rosters = _read(RAW / "rosters_weekly.parquet", (
        "season", "team", "position", "status", "full_name", "birth_date",
        "gsis_id", "pfr_id", "week", "game_type", "years_exp"))
    # An ID mapping, not a statistic, so any season's row may supply it.
    pfr_ids = (rosters.dropna(subset=["gsis_id", "pfr_id"])
               .drop_duplicates("gsis_id").set_index("gsis_id")["pfr_id"])

    rows = rosters[(rosters["season"] == season) & (rosters["game_type"] == "REG")]
    rows = rows.assign(team=rows["team"].replace(TEAM_MAP))
    rows = rows[rows["week"] == rows.groupby("team")["week"].transform(week)]
    order = {"ACT": 0, "INA": 1, "RES": 2}
    rows = rows[rows["status"].isin(order)]
    rows = rows.sort_values(
        ["status", "team", "full_name"], kind="mergesort",
        key=lambda c: c.map(order) if c.name == "status" else c)
    rows = rows.assign(pfr_id=rows["pfr_id"].fillna(rows["gsis_id"].map(pfr_ids)))
    keys = rows["gsis_id"].fillna(rows["pfr_id"]).fillna(
        rows["full_name"] + "|" + rows["team"])
    return rows.assign(player_id=keys).drop_duplicates("player_id")


def _build_players(season, finished=False):
    """[(team, Player)] for every Week 1 candidate.

    ``finished``: the season's last rosters, rated on that season's own snaps.
    Ages and contracts are still the season's; the offseason moves them on.
    """
    rows = _candidates(season, "max" if finished else "min")
    rated = season + finished
    snaps = snap_impact(_snap_table(rated), rated)
    by_pfr = snaps["impact"].to_dict()
    name_keys = [(_name_key(p), _group(pos))
                 for p, pos in zip(snaps["player"], snaps["position"])]
    once = {k for k in name_keys if name_keys.count(k) == 1}
    by_name = {k: v for k, v in zip(name_keys, snaps["impact"]) if k in once}
    rookies = _rookie_impacts(season)
    years_by_id, years_by_name = _contract_years(season)

    built = []
    for row in rows.itertuples(index=False):
        experience = 0 if pd.isna(row.years_exp) else int(row.years_exp)
        if pd.isna(row.birth_date):
            age = 22 + experience
        else:
            born = pd.Timestamp(row.birth_date)
            age = season - born.year - ((born.month, born.day) > (9, 1))

        impact = by_pfr.get(row.pfr_id)
        if impact is None:
            impact = by_name.get((_name_key(row.full_name), _group(row.position)))
        if impact is None and experience == 0:
            impact = rookies.get(row.gsis_id, UNDRAFTED_IMPACT)
        if impact is None:
            impact = UNKNOWN_VETERAN_IMPACT

        years = years_by_id.get(row.gsis_id,
                                years_by_name.get(_name_key(row.full_name)))
        if years is None:
            years = 4 if experience == 0 else 1

        player = Player(
            row.player_id, row.full_name, row.position or "DB", int(age),
            round(float(impact), 3), int(years), years_exp=experience)
        if row.status == "RES":
            player.injury_status, player.injury_weeks_left = "IR", RESERVE_WEEKS
        built.append((row.team, player))
    return built


def _pick_roster(players):
    """Split into (53 keepers, rest): position minimums first, then the best."""
    ranked = sorted(players, key=lambda p: (-p.impact_rating, p.player_id))
    keep = [p for group, minimum in ROSTER_MINIMUMS.items()
            for p in [c for c in ranked if c.group == group][:minimum]]
    chosen = {p.player_id for p in keep}
    keep += [p for p in ranked if p.player_id not in chosen][:ROSTER_SIZE - len(keep)]
    chosen = {p.player_id for p in keep}
    return keep, [p for p in ranked if p.player_id not in chosen]


def _fill(league, keep):
    """Add replacement players until minimums and 53 are met."""
    for group, minimum in ROSTER_MINIMUMS.items():
        for _ in range(minimum - sum(p.group == group for p in keep)):
            if len(keep) >= ROSTER_SIZE:
                spare = min(
                    (p for p in keep if sum(q.group == p.group for q in keep)
                     > ROSTER_MINIMUMS.get(p.group, 0)),
                    key=lambda p: (p.impact_rating, p.player_id))
                keep.remove(spare)
            keep.append(league.new_player(group, UNDRAFTED_IMPACT, 23))
    groups = list(ROSTER_MINIMUMS)
    for index in range(ROSTER_SIZE - len(keep)):
        keep.append(league.new_player(groups[index % len(groups)],
                                      UNDRAFTED_IMPACT, 23))
    return keep


def _org(season, path):
    """team -> (gm_tier, owner_tier) for the season, {} when unavailable."""
    if not Path(path).exists():
        return {}
    table = pd.read_csv(path)
    needed = {"team", "season_start", "season_end",
              "gm_aggressiveness_tier", "owner_meddling_tier"}
    if not needed <= set(table.columns):
        return {}
    table = table[(table["season_start"] <= season) & (table["season_end"] >= season)]
    return {row.team: (int(row.gm_aggressiveness_tier), int(row.owner_meddling_tier))
            for row in table.itertuples(index=False)}


def _h2h(schedules, season):
    """Coach-pair records from all games before ``season``."""
    records = final_pair_records(schedules[schedules["season"] < season])
    return {
        frozenset((r.coach, r.opponent)): {
            "games": int(r.games), "ties": int(r.ties),
            "wins": {r.coach: int(r.wins), r.opponent: int(r.losses)}}
        for r in records.itertuples(index=False)}


def _stat_model(season):
    """stat -> (slope, intercept) against points scored, from season - 1."""
    suffix = "_warmup" if season - 1 < SEASONS[0] else ""
    schedules = _read(RAW / f"schedules{suffix}.parquet")
    games = ce.completed_games(schedules[schedules["season"] == season - 1])
    pbp = _read(RAW / f"pbp{suffix}.parquet", tuple(ce.PBP_COLUMNS))
    pbp = pbp[pbp["game_id"].isin(games["game_id"])]
    stats = ce.team_game_stats(pbp, games)
    return {
        name: tuple(float(v) for v in np.polyfit(
            stats["points_scored"], stats[name], 1))
        for name in MODELLED_STATS}


def _preseason_stats(season):
    """team -> Phase 1 features going into its first game of the season."""
    frame = _read(ONFIELD)
    frame = frame[frame["season"] == season]
    stats = {}
    names = [c[len("home_"):] for c in frame.columns
             if c.startswith("home_") and c[len("home_"):] not in
             ("team", "score", "rest")]
    for row in frame.sort_values(["week", "gameday"]).to_dict("records"):
        for side in ("home", "away"):
            team = row[f"{side}_team"]
            if team not in stats:
                stats[team] = {n: float(row[f"{side}_{n}"]) for n in names}
                stats[team]["games_played"] = 0
    return stats


def _climate(season):
    """team -> (is_dome, {month: (temp, wind)}) from the three prior seasons."""
    frame = _read(ONFIELD)
    past = frame[frame["season"].between(season - 3, season - 1)
                 & (frame["is_neutral"] == 0)]
    out = {}
    for team, games in past.groupby("home_team"):
        outdoor = games[games["is_dome"] == 0]
        months = pd.to_datetime(outdoor["gameday"]).dt.month
        table = outdoor.groupby(months)[["temp", "wind"]].median()
        out[team] = (bool(games["is_dome"].mean() > 0.5), {
            int(m): (float(r.temp), float(r.wind)) for m, r in table.iterrows()})
    return out


def seed_league(season: int, org_path=ARCHETYPES, h2h=True) -> LeagueState:
    """The league as it stood before Week 1 of ``season`` (2015-2025)."""
    if season not in SEASONS:
        raise ValueError(f"can only seed {SEASONS[0]}-{SEASONS[-1]}, not {season}")

    preseason = _preseason_stats(season)
    league = _assemble(season, _build_players(season), org_path, h2h_before=season)
    for code, team in league.teams.items():
        team.rolling_stats = dict(preseason[code])
        team.preseason_stats = dict(preseason[code])
    if not h2h:
        league.h2h = {}
    league.stat_model = _stat_model(season)
    attach_careers(league, season)
    league.schedule = load_real_schedule(season, RAW / "schedules.parquet")
    return league


def seed_finished_season(season: int, org_path=ARCHETYPES) -> LeagueState:
    """The league the day after ``season`` ended, before any offseason move.

    Records, points and rolling stats are the season's real ones. Playing on
    needs ``SeasonSimulator.run_offseason`` first.
    """
    if season not in SEASONS:
        raise ValueError(f"can only seed {SEASONS[0]}-{SEASONS[-1]}, not {season}")
    schedules = _read(RAW / "schedules.parquet")
    played = schedules[schedules["season"] == season]
    if played["home_score"].isna().any() or not (played["game_type"] == "SB").any():
        raise ValueError(f"season {season} is not finished in {RAW}")
    league = _assemble(season, _build_players(season, finished=True), org_path,
                       h2h_before=season + 1, last_coach=True)
    games = ce.completed_games(played)
    for row in games[games["game_type"] == "REG"].itertuples(index=False):
        for team, scored, allowed in (
                (league.teams[row.home_team], int(row.home_score), int(row.away_score)),
                (league.teams[row.away_team], int(row.away_score), int(row.home_score))):
            team.points_for += scored
            team.points_against += allowed
            team.wins += scored > allowed
            team.losses += scored < allowed
            team.ties += scored == allowed

    pbp = _read(RAW / "pbp.parquet", tuple(ce.PBP_COLUMNS))
    stats = ce.team_game_stats(pbp[pbp["game_id"].isin(games["game_id"])], games)
    for code, rows in stats.sort_values(["week", "gameday"]).groupby("team"):
        team = league.teams[code]
        values = rows[ce.GAME_STATS].rename(columns=ce.FEATURE_NAMES)
        team.rolling_stats = {"games_played": len(rows), **values.mean().to_dict()}
        for span in ce.EWMA_SPANS:
            ending = values.ewm(span=span).mean().iloc[-1]
            team.rolling_stats.update({f"{k}_ewm{span}": v for k, v in ending.items()})
        team.preseason_stats = dict(team.rolling_stats)
        # The offseason turns these into next year's preseason figures.
        team.stat_state = {"games": len(rows), **values.sum().to_dict()}
    league.stat_model = _stat_model(season + 1)
    attach_careers(league, season, finished=True)
    for code, share in _win_shares(schedules, season - 1).items():
        league.teams[code].prior_win_pct = share
    return league


def _win_shares(schedules, season) -> dict:
    """team -> share of its regular-season games won, {} for an unknown season."""
    games = ce.completed_games(schedules[schedules["season"] == season])
    games = games[games["game_type"] == "REG"]
    margin = (games["home_score"] - games["away_score"]).to_numpy()
    results = pd.DataFrame({
        "team": [*games["home_team"], *games["away_team"]],
        "won": np.concatenate([(margin > 0) + 0.5 * (margin == 0),
                               (margin < 0) + 0.5 * (margin == 0)])})
    return results.groupby("team")["won"].mean().to_dict()


def _assemble(season, players, org_path, h2h_before, last_coach=False) -> LeagueState:
    """Rosters, coaches, tiers and climate; no statistics and no schedule."""
    schedules = _read(RAW / "schedules.parquet")
    openers = schedules[schedules["season"] == season].sort_values(
        ["week", "gameday"], ascending=not last_coach)
    coaches = {}
    for row in openers.itertuples(index=False):
        for team, coach in ((row.home_team, row.home_coach),
                            (row.away_team, row.away_coach)):
            coaches.setdefault(TEAM_MAP.get(team, team), coach)

    org = _org(season, org_path)
    climate = _climate(h2h_before)
    league = LeagueState(season=season, teams={})
    rosters = {team: [] for team in DIVISIONS}
    for team, player in players:
        rosters[team].append(player)

    unsigned = []
    for code, (conference, division) in DIVISIONS.items():
        keep, rest = _pick_roster(rosters[code])
        unsigned += rest
        gm_tier, owner_tier = org.get(code, (NEUTRAL_TIER, NEUTRAL_TIER))
        is_dome, months = climate.get(code, (False, {}))
        league.teams[code] = Team(
            team=code, conference=conference, division=division,
            roster=_fill(league, keep), head_coach=coaches.get(code, "Unknown"),
            gm_tier=gm_tier, owner_tier=owner_tier,
            is_dome=is_dome, climate=months)

    unsigned.sort(key=lambda p: (-p.impact_rating, p.player_id))
    for player in unsigned[:FREE_AGENT_POOL]:
        player.contract_years_left = 0
        player.injury_status, player.injury_weeks_left = "Healthy", 0
        league.free_agents.append(player)

    set_strength_reference(league)
    league.h2h = _h2h(schedules, h2h_before)
    return league


def set_strength_reference(league):
    """Make 1.0 mean "a league-average team with everyone healthy"."""
    reference = {
        side: float(np.mean([starter_value(t.roster, side)
                             for t in league.teams.values()]))
        for side in ("offense", "defense")}
    for team in league.teams.values():
        team.strength_reference = dict(reference)

"""How a player's next season is likely to go, in five impact buckets.

Before each season every player gets a probability for each bucket, from "very
negative" to "very positive", given his impact rating (share of snaps), how he has
performed, his age, contract, a change of team and the games he just missed. The
probabilities come from an ordered logistic regression on real 2015-2022 seasons.
Each position has its own weights, pulled toward those of all positions together.

Two signs are fixed in advance. A higher impact rating never lowers a player's
chances, and age past the peak and missed games never raise them: the few who still
start at 40 are a filtered group and would otherwise make old age look harmless.
For the same reason, a regular past his peak who then lost his job or retired counts
as a "very negative" season, at half weight.

The buckets are slices of the real ``season_values`` of regulars at the position,
with at least eight full games so that a few bad throws do not count as a season:
the worst 10%, the next 20%, the middle 40%, the next 20% and the best 10%.

The training data and the simulator call the same functions, so a simulated player
is judged exactly as a real one.

Usage (from the repo root, after fetch_nfl_data.py and rookie_impact.py):
    python src/data/player_outlook.py
"""

import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from src.data.constants import SEASON, SEASONS, TEAM, TEAM_MAP, WEEK
from src.data.player_value import (
    RAW, REGULAR_SHARE, VALUE_GROUPS, game_values, load_plays, load_snaps,
    season_values)
from src.data.scale_features import TRAIN_SEASONS
from src.sim import seeder
from src.sim.models import FORM_PRIOR_GAMES, POSITION_GROUPS

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
GAMES = PROCESSED / "player_game_values.parquet"
OUTLOOK = PROCESSED / "player_outlook.parquet"
MODEL = PROCESSED / "player_outlook.json"

BUCKETS = ("very negative", "negative", "neutral", "positive", "very positive")
BUCKET_EDGES = (0.10, 0.30, 0.70, 0.90)
PREDICTORS = ("impact", "form", "known", "young", "past_peak", "well_past_peak",
              "contract_year", "rookie_deal", "cap_share", "new_team", "traded",
              "missed", "missed_past_peak")
FORM_DECAY = 0.6  # weight of a season against the one after it
MIN_GAMES = 4  # games that make a season's value worth learning from
FULL_GAMES = 8  # full games that let a season define the buckets
# Ages from which players at the position have tended to decline.
PEAK_AGE = {"QB": 33, "RB": 26, "WR": 28, "TE": 29, "OL": 30, "DL": 28, "LB": 28,
            "DB": 28}
WITHIN = np.linspace(0, 1, 11)  # quantiles kept inside each bucket
POOLING = 20.0  # how strongly a position is held to the all-position weights
LOST_JOB_WEIGHT = 0.5  # some of them retired while still playing well
NEVER_NEGATIVE = ("impact", "form")
NEVER_POSITIVE = ("past_peak", "well_past_peak", "missed",
                  "missed_past_peak")


def form(history):
    """(form, games known) from [(value, games), ...], oldest season first.

    ``form`` is a recency-weighted mean value, shrunk toward the average player.
    """
    total = games = 0.0
    for value, weight in history:
        total = FORM_DECAY * total + value * weight
        games = FORM_DECAY * games + weight
    return total / (games + FORM_PRIOR_GAMES), games


def predictors(group, impact, form_, known, age, contract_year, rookie_deal,
               cap_share, new_team, traded, missed) -> np.ndarray:
    """(players, len(PREDICTORS)). Every argument is an array over players."""
    peak = np.array([PEAK_AGE[g] for g in group], float)
    age = np.asarray(age, float)
    return np.column_stack([
        impact, form_, np.minimum(np.asarray(known, float) / 16, 2.0),
        np.clip(24 - age, 0, 3), np.clip(age - peak, 0, 4),
        np.clip(age - peak - 4, 0, 6), contract_year, rookie_deal,
        np.minimum(np.asarray(cap_share, float) * 10, 2.5), new_team, traded,
        missed, missed * (age > peak)]).astype(float)


def _bucket_chances(outlook, cuts) -> np.ndarray:
    """(players, 5) from each player's outlook score and the four cut points."""
    below = expit(np.asarray(cuts) - np.asarray(outlook)[:, None])
    ends = np.ones((len(below), 1))
    return np.diff(np.hstack([0 * ends, below, ends]), axis=1)


class OutlookModel:
    """The fitted buckets. ``params`` is plain JSON."""

    def __init__(self, params: dict):
        self.params = params
        self.groups = {
            group: {key: np.array(value) for key, value in fitted.items()}
            for group, fitted in params["groups"].items()}

    @classmethod
    def from_file(cls, path=MODEL):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path}: run src/data/player_outlook.py first")
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def probabilities(self, group, x) -> np.ndarray:
        """(players, 5), for players of any mix of positions."""
        group = np.asarray(group)
        out = np.zeros((len(group), len(BUCKETS)))
        for name in np.unique(group):
            fitted, rows = self.groups[name], group == name
            out[rows] = _bucket_chances(
                (x[rows] / fitted["scale"]) @ fitted["weights"], fitted["cuts"])
        return out

    def expected(self, group, chances) -> np.ndarray:
        """The value to expect from the bucket chances."""
        means = np.array([self.groups[g]["bucket_mean"] for g in group])
        return (chances * means).sum(axis=1)

    def draw(self, group, chances, rng):
        """(bucket numbers, values), one of each per player."""
        picks = rng.random((len(group), 2))
        bucket = np.minimum((picks[:, :1] > chances.cumsum(axis=1)).sum(axis=1),
                            len(BUCKETS) - 1)
        values = np.array([
            np.interp(u, WITHIN, self.groups[g]["within"][b])
            for g, b, u in zip(group, bucket, picks[:, 1])])
        return bucket, values


# ------------------------------------------------------------- real careers

def contracts_before(season) -> pd.DataFrame:
    """gsis_id -> contract_year, rookie_deal, cap_share for the season.

    A deal signed during the season's calendar year counts only when nothing
    earlier still covers the season. Otherwise an extension earned by playing well
    in October would be visible in September.
    """
    table = seeder._read(RAW / "contracts.parquet", (
        "gsis_id", "year_signed", "years", "apy_cap_pct", "draft_year"))
    table = table[table["gsis_id"].notna() & (table["year_signed"] > 0)
                  & (table["year_signed"] <= season)
                  & (table["year_signed"] + table["years"] > season)]
    table = table.assign(new=table["year_signed"] == season)
    table = table.sort_values(["new", "year_signed"], ascending=[True, False],
                              kind="mergesort").drop_duplicates("gsis_id")
    return pd.DataFrame({
        "contract_year": (table["year_signed"] + table["years"] - 1
                          == season).astype(float).to_numpy(),
        "rookie_deal": (table["draft_year"] == table["year_signed"]).astype(
            float).to_numpy(),
        "cap_share": table["apy_cap_pct"].fillna(0).to_numpy(float),
    }, index=table["gsis_id"].to_numpy())


def traded_before(season) -> set:
    """pfr_ids of players (not picks) traded between two seasons."""
    trades = seeder._read(RAW / "trades.parquet")
    dates = pd.to_datetime(trades["trade_date"])
    return set(trades.loc[
        trades["pick_season"].isna() & trades["pfr_id"].notna()
        & (dates >= f"{season}-02-15") & (dates < f"{season}-09-05"), "pfr_id"])


def preseason_table(season, history) -> pd.DataFrame:
    """Every rostered player's predictors going into a season.

    ``history`` is ``season_values`` of earlier seasons; later rows are ignored.
    """
    # Here because roster_strength.py builds on this module.
    from src.data.roster_strength import preseason_impacts, with_pfr_ids

    rows = seeder._read(RAW / "rosters_weekly.parquet", (
        SEASON, WEEK, TEAM, "position", "gsis_id", "pfr_id", "years_exp", "birth_date"))
    rows = with_pfr_ids(rows)
    rows = rows[(rows[SEASON] == season) & rows["gsis_id"].notna()]
    rows = rows.sort_values(WEEK, kind="mergesort").drop_duplicates("gsis_id")
    rows = rows.assign(
        group=rows["position"].map(lambda p: POSITION_GROUPS.get(p, p)),
        team=rows[TEAM].replace(TEAM_MAP))
    rows = rows[rows["group"].isin(VALUE_GROUPS)].reset_index(drop=True)

    past = history[history[SEASON] < season].sort_values(SEASON)
    careers = {player: form(zip(h["value"], h["weight"]))
               for player, h in past.groupby("gsis_id")}
    last = past[past[SEASON] == season - 1].set_index("gsis_id")
    known = rows["gsis_id"].map(lambda p: careers.get(p, (0.0, 0.0)))
    born = pd.to_datetime(rows["birth_date"])
    age = season - born.dt.year - ((born.dt.month * 100 + born.dt.day) > 901)
    contract = contracts_before(season).reindex(rows["gsis_id"])
    out = pd.DataFrame({
        "gsis_id": rows["gsis_id"], SEASON: season, TEAM: rows["team"],
        "group": rows["group"],
        "impact": preseason_impacts(season, rows).to_numpy(float),
        "form": [k[0] for k in known], "known": [k[1] for k in known],
        "age": age.fillna(22 + rows["years_exp"].fillna(0)).to_numpy(float),
        # No contract on file is nearly always a one-year minimum deal.
        "contract_year": contract["contract_year"].fillna(1.0).to_numpy(),
        "rookie_deal": contract["rookie_deal"].fillna(0.0).to_numpy(),
        "cap_share": contract["cap_share"].fillna(0.0).to_numpy()})
    before = rows["gsis_id"].map(last["team"])
    out["new_team"] = (before.notna() & (before != rows["team"])).astype(float)
    out["traded"] = (rows["pfr_id"].isin(traded_before(season))
                     & (out["new_team"] == 1)).astype(float)
    played = rows["gsis_id"].map(last["games"])
    veteran = rows["years_exp"].fillna(0) > 0
    out["missed"] = np.where(
        veteran, (1 - played.fillna(0) / 16).clip(0, 1), 0.0)
    return out


def lost_jobs(season, history) -> pd.DataFrame:
    """Last season's regulars past their peak who hardly played this season.

    The same columns as ``preseason_table``, for fitting only.
    """
    last = history[(history[SEASON] == season - 1) & (history["share"] >= 0.6)
                   & (history["weight"] >= 8)]
    now = history[(history[SEASON] == season) & (history["games"] >= MIN_GAMES)]
    last = last[~last["gsis_id"].isin(now["gsis_id"])].reset_index(drop=True)
    births = seeder._read(RAW / "rosters_weekly.parquet", ("gsis_id", "birth_date"))
    births = births.dropna().drop_duplicates("gsis_id").set_index("gsis_id")
    age = season - 1 + 0.5 - pd.to_datetime(
        last["gsis_id"].map(births["birth_date"])).dt.year
    past = history[history[SEASON] < season].sort_values(SEASON)
    known = [form(zip(h["value"], h["weight"])) for h in (
        past[past["gsis_id"] == player] for player in last["gsis_id"])]
    # The deal they were on, so that losing a job is not mistaken for being unpaid.
    contract = contracts_before(season - 1).reindex(last["gsis_id"]).fillna(
        {"contract_year": 1.0, "rookie_deal": 0.0, "cap_share": 0.0})
    out = last[["gsis_id", "group"]].assign(**{
        SEASON: season, "impact": last["share"], "form": [k[0] for k in known],
        "known": [k[1] for k in known], "age": np.floor(age + 0.5),
        **{name: contract[name].to_numpy() for name in contract},
        "new_team": 0.0, "traded": 0.0,
        "missed": (1 - last["games"] / 16).clip(0, 1)})
    return out[out["age"] > out["group"].map(PEAK_AGE)]


def matrix(table) -> np.ndarray:
    return predictors(table["group"], *(table[name].to_numpy(float) for name in (
        "impact", "form", "known", "age", "contract_year", "rookie_deal",
        "cap_share", "new_team", "traded", "missed")))


def _fit_ordered(x, bucket, sample_weight, centre=None):
    """Weights and cut points by penalised maximum likelihood."""
    count = x.shape[1]
    held_to = np.zeros(count) if centre is None else centre
    strength = 1.0 if centre is None else POOLING
    rows = np.arange(len(bucket))

    def loss(z):
        cuts = z[count] + np.concatenate([[0], np.cumsum(np.exp(z[count + 1:]))])
        chance = _bucket_chances(x @ z[:count], cuts)[rows, bucket]
        return (-(sample_weight * np.log(chance + 1e-12)).sum()
                + strength * ((z[:count] - held_to) ** 2).sum())

    limits = [(0, None) if name in NEVER_NEGATIVE else
              (None, 0) if name in NEVER_POSITIVE else (None, None)
              for name in PREDICTORS] + [(None, None)] * 4
    start = np.concatenate([held_to, [-2.0], np.zeros(3)])
    z = minimize(loss, start, method="L-BFGS-B", bounds=limits,
                 options={"maxfun": 100_000}).x
    return z[:count], z[count] + np.concatenate([[0], np.cumsum(np.exp(z[count + 1:]))])


def fit_model(table, lost) -> dict:
    """Fit on rows with a ``value`` from the training seasons, and ``lost_jobs``."""
    lost = lost[lost[SEASON].isin(TRAIN_SEASONS)]
    data = table[table[SEASON].isin(TRAIN_SEASONS) & (table["games"] >= MIN_GAMES)
                 & table["value"].notna()]
    scale = matrix(data).std(axis=0)
    parts = {}
    for group in VALUE_GROUPS:
        rows = data[data["group"] == group]
        regular = rows.loc[(rows["share"] >= REGULAR_SHARE)
                           & (rows["weight"] >= FULL_GAMES), "value"]
        edges = regular.quantile(list(BUCKET_EDGES)).to_numpy()
        # A regular's season says more than a few snaps in garbage time.
        trust = np.clip(rows["share"] * rows["games"] / 12, 0.05, 1).to_numpy()
        gone = lost[lost["group"] == group]
        parts[group] = (
            np.vstack([matrix(rows), matrix(gone)]) / scale,
            np.concatenate([np.searchsorted(edges, rows["value"]),
                            np.zeros(len(gone), int)]),
            np.concatenate([trust, np.full(len(gone), LOST_JOB_WEIGHT)]),
            regular, edges)
    pooled, _ = _fit_ordered(*(np.concatenate([part[n] for part in parts.values()])
                               for n in range(3)))
    groups = {}
    for group, (x, bucket, trust, regular, edges) in parts.items():
        weights, cuts = _fit_ordered(x, bucket, trust, pooled)
        within = [np.quantile(regular[np.searchsorted(edges, regular) == b], WITHIN)
                  for b in range(len(BUCKETS))]
        groups[group] = {
            "edges": edges.tolist(), "scale": scale.tolist(),
            "weights": weights.tolist(), "cuts": cuts.tolist(),
            "bucket_mean": [float(np.mean(w)) for w in within],
            "within": [w.tolist() for w in within], "player_seasons": len(x)}
    return {"predictors": list(PREDICTORS), "buckets": list(BUCKETS),
            "fitted_on": [min(TRAIN_SEASONS), max(TRAIN_SEASONS)],
            "all_positions": pooled.tolist(), "groups": groups}


def fit_role_shift(table) -> float:
    """Snap share gained next season per unit of value above expectation.

    For players with the same share and outlook: a full-time starter has no room to
    gain, which would otherwise hide the reward for playing well.
    """
    data = table[table[SEASON].isin(TRAIN_SEASONS) & (table["games"] >= 8)]
    following = data.assign(**{SEASON: data[SEASON] - 1})[["gsis_id", SEASON, "share"]]
    pairs = data.merge(following, on=["gsis_id", SEASON], suffixes=("", "_next"))
    surprise = pairs["value"] - pairs["expected"]
    x = np.column_stack([np.ones(len(pairs)), surprise, pairs["share"],
                         pairs["expected"]])
    return float(np.linalg.lstsq(x, pairs["share_next"], rcond=None)[0][1])


def fit_market(table) -> dict:
    """group -> (level, per impact, per form) of a contract's share of the cap."""
    data = table[table[SEASON].isin(TRAIN_SEASONS) & (table["cap_share"] > 0)]
    parts = {group: data[(data["group"] == group) & (data["rookie_deal"] == 0)]
             for group in VALUE_GROUPS}
    parts["rookie"] = data[(data["rookie_deal"] == 1) & (data["known"] == 0)]
    out = {}
    for name, rows in parts.items():
        x = np.column_stack([np.ones(len(rows)), rows["impact"], rows["form"]])
        out[name] = np.linalg.lstsq(x, rows["cap_share"], rcond=None)[0].tolist()
    return out


def build():
    """(game values, preseason table with outlook, model parameters)."""
    games = game_values(load_plays(), load_snaps())
    history = season_values(games)
    table = pd.concat([preseason_table(season, history) for season in SEASONS],
                      ignore_index=True)
    table = table.merge(history[["gsis_id", SEASON, "value", "games", "weight", "share"]],
                        on=["gsis_id", SEASON], how="left")
    table["games"] = table["games"].fillna(0)
    lost = pd.concat([lost_jobs(season, history) for season in TRAIN_SEASONS],
                     ignore_index=True)
    params = fit_model(table, lost)
    model = OutlookModel(params)
    chances = model.probabilities(table["group"], matrix(table))
    for n, name in enumerate(BUCKETS):
        table[f"p_{name.replace(' ', '_')}"] = chances[:, n]
    table["expected"] = model.expected(table["group"], chances)
    params["role_shift"] = fit_role_shift(table)
    params["market"] = fit_market(table)
    return games, table, params


def main():
    games, table, params = build()
    games.to_parquet(GAMES, index=False)
    table.to_parquet(OUTLOOK, index=False)
    MODEL.write_text(json.dumps(params), encoding="utf-8")
    print(f"{len(games):,} player games -> {GAMES}\n{len(table):,} player seasons "
          f"-> {OUTLOOK}\n-> {MODEL}")


if __name__ == "__main__":
    main()

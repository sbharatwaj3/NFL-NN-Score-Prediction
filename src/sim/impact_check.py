"""Does each factor really change results? One change at a time, full seasons.

Eight teams (every fourth, alphabetically) get the change and the other 24 do not.
Every factor is played in a "good" and a "bad" version from the same starting
league, and the figure is how many more wins the eight teams average in the good
one. The league starts from the end of 2025 and plays 2026; a draft class is judged
on the average of its first three seasons. Weather hits both teams alike, so it is measured in points.

Usage (from the repo root, after train.py and player_outlook.py):
    python src/sim/impact_check.py [--n-sims 40] [--workers 7]

Writes data/processed/phase4c_impact.json.
"""

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.data.player_outlook import PEAK_AGE
from src.data.player_value import VALUE_GROUPS
from src.sim import monte_carlo as mc
from src.sim.development import PlayerDevelopment
from src.sim.event_engine import PARAMS_PATH, EmpiricalEventEngine

OUTPUT = Path(__file__).resolve().parents[2] / "data" / "processed" / "phase4c_impact.json"
TREATED = mc.TEAMS[::4]
SEASON_LONG = 30  # weeks
SEASONS = {"Top three rookies star or bust": 3}  # to average over; others play one
CALM, WINDY = 0.0, 20.0  # mph


def _force(sim, players, bucket):
    """Make these players' season land in the middle of a bucket (0 to 4)."""
    for p in players:
        if p.group in VALUE_GROUPS:
            p.season_value = float(sim.development.model.groups[p.group]["bucket_mean"][bucket])


def _quarterback(sim, team, good):
    _force(sim, [mc.starting_quarterback(team)], 4 if good else 0)


def _lineup(sim, team, good):
    _force(sim, [p for p in team.roster if p.group != "QB" and p.impact_rating > 0.4],
           3 if good else 1)


def _aging(sim, team, good):
    """The same starters just before their peak age or five years past it."""
    for p in team.roster:
        if p.group in PEAK_AGE and p.impact_rating > 0.4:
            p.age = PEAK_AGE[p.group] + (-1 if good else 5)
    sim.development._draw(team.roster, sim.rng)


def _trade(sim, team, good):
    """Get (or give up) two of the best receivers or pass defenders by trade."""
    league = sim.league
    for group in ("WR", "DB"):
        others = [(t, p) for c, t in sorted(league.teams.items()) if c not in TREATED
                  for p in t.roster if p.group == group]
        own = [p for p in team.roster if p.group == group]
        partner, theirs = (max if good else min)(others, key=lambda x: x[1].appeal)
        mine = (min if good else max)(own, key=lambda p: p.appeal)
        league.trade(team.team, mine, partner.team, theirs)
        sim.development.after_trade([mine, theirs], sim.rng)


def _draft(sim, team, good):
    """This year's rookies turn out as stars or as busts."""
    rookies = sorted((p for p in team.roster if p.years_exp == 0
                      and p.group in VALUE_GROUPS), key=lambda p: -p.impact_rating)[:3]
    for p in rookies:
        p.impact_rating = 0.85 if good else 0.1
    _force(sim, rookies, 4 if good else 0)


def _quarterback_injury(sim, team, good):
    if not good:
        sim.league.injure(team.team, mc.starting_quarterback(team), SEASON_LONG)


def _injuries(sim, team, good):
    """Six other starters out for the year."""
    if not good:
        starters = sorted((p for p in team.roster if p.group in VALUE_GROUPS
                           and p.group != "QB"), key=lambda p: -p.impact_rating)[:6]
        for p in starters:
            sim.league.injure(team.team, p, SEASON_LONG)


def _owner(sim, team, good):
    team.owner_tier = 1 if good else 3


def _manager(sim, team, good):
    team.gm_tier = 3 if good else 1


def _coach(sim, team, good):
    """A head coach who has always beaten, or always lost to, everyone else."""
    for other in sim.league.teams.values():
        if other.head_coach != team.head_coach:
            wins = {team.head_coach: 8 * good, other.head_coach: 8 * (not good)}
            sim.league.h2h[frozenset(wins)] = {"games": 8, "ties": 0, "wins": wins}


FACTORS = {
    "Quarterback has a great or awful year": _quarterback,
    "Other starters all a bucket up or down": _lineup,
    "Starters in their prime or past it": _aging,
    "Two stars traded in or away": _trade,
    "Top three rookies star or bust": _draft,
    "Quarterback healthy or out all year": _quarterback_injury,
    "Six other starters healthy or out": _injuries,
    "Owner tier best or worst": _owner,
    "GM tier most or least aggressive": _manager,
    "Coach owns or is owned by every rival": _coach,
}


def _start(snapshot):
    import torch
    torch.set_num_threads(1)
    mc._shared.update(snapshot=snapshot,
                      params=json.loads(PARAMS_PATH.read_text(encoding="utf-8")))


def _play(job):
    """Mean wins of the treated teams in one season."""
    name, good, run, base_seed = job
    league, predictor = pickle.loads(mc._shared["snapshot"])
    league.event_log = mc.CountingLog()
    sim = mc.HeadlessSimulator(
        league, np.random.default_rng([base_seed, run]),
        events=EmpiricalEventEngine(mc._shared["params"]), predictor=predictor,
        development=PlayerDevelopment.from_file())
    sim.run_offseason()
    sim._draw_buckets()
    for code in TREATED:
        FACTORS[name](sim, league.teams[code], good)
    wins = []
    for season in range(SEASONS.get(name, 1)):
        if season:
            sim.run_offseason()
        standings = sim.simulate_season().standings
        wins += [standings[c][0] + 0.5 * standings[c][2] for c in TREATED]
    return float(np.mean(wins))


def measure(n_sims, workers=None, base_seed=0, factors=tuple(FACTORS), snapshot=None):
    """factor -> wins gained from bad to good, with its standard error."""
    jobs = [(name, good, run, base_seed) for name in factors
            for good in (True, False) for run in range(n_sims)]
    with ProcessPoolExecutor(min(workers or mc.default_workers(), len(jobs)),
                             initializer=_start,
                             initargs=(snapshot or mc.build_snapshot(),)) as pool:
        wins = np.array(list(pool.map(_play, jobs, chunksize=4))).reshape(
            len(factors), 2, n_sims)
    out = {}
    for name, (good, bad) in zip(factors, wins):
        gain = good - bad
        out[name] = {"good": float(good.mean()), "bad": float(bad.mean()),
                     "wins": float(gain.mean()),
                     "standard_error": float(gain.std(ddof=1) / np.sqrt(n_sims))}
    return out


def weather(snapshot) -> float:
    """Total points lost in a 20 mph wind, averaged over 32 outdoor matchups."""
    league, predictor = pickle.loads(snapshot)
    league.season += 1
    codes = mc.TEAMS
    lost = []
    for home, away in zip(codes, codes[5:] + codes[:5]):
        calm, windy = (predictor._expected(
            league.teams[home], league.teams[away],
            {"wind": wind, "temp": 50.0, "is_dome": False})[0][:2].sum()
            for wind in (CALM, WINDY))
        lost.append(calm - windy)
    return float(np.mean(lost))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mc.add_arguments(parser, 40, 0)
    parser.add_argument("--only", nargs="+", metavar="WORD",
                        help="redo just the factors whose names contain a word")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    snapshot = mc.build_snapshot()
    chosen = [name for name in FACTORS
              if not args.only or any(word in name for word in args.only)]
    result = measure(args.n_sims, args.workers, args.base_seed, chosen, snapshot)
    for values in result.values():
        values["n_sims"] = args.n_sims
    if args.only and args.output.exists():
        saved = json.loads(args.output.read_text(encoding="utf-8"))["factors"]
        result = {**{k: v for k, v in saved.items() if k in FACTORS}, **result}
    lost = weather(snapshot)
    for name, r in sorted(result.items(), key=lambda x: -x[1]["wins"]):
        print(f"{name:40s}{r['bad']:6.1f} ->{r['good']:5.1f} wins"
              f"{r['wins']:+7.2f} +- {r['standard_error']:.2f}")
    print(f"{'20 mph wind instead of calm':40s}{-lost:+.2f} total points a game")
    args.output.write_text(json.dumps(
        {"points_lost_to_wind": lost, "teams": TREATED, "factors": result}, indent=1),
        encoding="utf-8")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()

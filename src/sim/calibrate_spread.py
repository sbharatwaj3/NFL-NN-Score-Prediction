"""How far apart do simulated win totals end up, for each size of season swing?

``GRUScorePredictor.season_swing`` is the only setting tried. Simulated seasons are
compared with real ones through 2023; 2024-2025 is never read. Margins should not
move, because the game noise shrinks as the swing grows.

Usage (from the repo root, after train.py and fit_event_models.py):
    python src/sim/calibrate_spread.py [--swings 0 2 3] [--n-sims 24] [--workers 10]

Writes data/processed/phase5_spread.json.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.data.constants import SEASONS
from src.sim import monte_carlo as mc
from src.sim.backtest_2024_2025 import actual_season
from src.sim.fit_event_models import THROUGH_SEASON
from src.sim.gru_predictor import SEASON_SWING, GRUScorePredictor

OUTPUT = Path(__file__).resolve().parents[2] / "data" / "processed" / "phase5_spread.json"
FIRST, LAST = 2027, 2029
STATS = ("win_std", "mov", "ppg", "home_win_rate")


def with_swing(snapshot, swing) -> bytes:
    """The same league with a predictor of another swing."""
    league, _ = pickle.loads(snapshot)
    predictor = GRUScorePredictor(fast=True, season_swing=swing)
    predictor.seed_history(league, before=league.season + 1)
    return pickle.dumps((league, predictor), protocol=pickle.HIGHEST_PROTOCOL)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mc.add_arguments(parser, 24, 2023)
    parser.add_argument("--swings", type=float, nargs="+", default=[0.0, SEASON_SWING])
    args = parser.parse_args(argv)
    real = [actual_season(s) for s in SEASONS if s <= THROUGH_SEASON]
    report = {"real_seasons": [SEASONS[0], THROUGH_SEASON], "chosen": SEASON_SWING,
              "real": {stat: {"mean": float(np.mean([r[stat] for r in real])),
                              "low": float(min(r[stat] for r in real)),
                              "high": float(max(r[stat] for r in real))}
                       for stat in STATS}, "swings": {}}
    columns = (*STATS, "player_age")
    print(f"{'swing':14s}" + "".join(f"{c:>15s}" for c in columns))
    snapshot = mc.build_snapshot()
    for swing in args.swings:
        rollouts, _ = mc.run_rollouts(with_swing(snapshot, swing), args.n_sims, LAST,
                                      args.base_seed, args.workers, progress=False)
        _, _, league = mc.stack(rollouts, FIRST)
        row = {c: float(league[c].mean()) for c in columns}
        row["win_std_error"] = float(league["win_std"].mean(axis=1).std(ddof=1)
                                     / np.sqrt(args.n_sims))
        report["swings"][str(swing)] = row
        print(f"{swing:<14g}" + "".join(f"{row[c]:15.3f}" for c in columns)
              + f"   (win_std +- {row['win_std_error']:.3f})", flush=True)
    for name in ("mean", "low", "high"):
        print(f"{'real ' + name:14s}" + "".join(
            f"{report['real'][stat][name]:15.3f}" for stat in STATS))
    OUTPUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"-> {OUTPUT}")


if __name__ == "__main__":
    main()

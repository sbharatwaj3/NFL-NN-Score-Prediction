"""Benchmark the trained model on the held-out 2024-2025 test seasons.

Two "combined errors" are reported, and they are on different scales:

* ``combined_error`` = mean |margin error| + mean |total points error|, this
  project's headline figure since Phase 3.
* ``v1_combined_error`` = the mean over games of
  (|margin error| + |total points error|) / 2, exactly V1's "Spread+Differential
  Average" (github.com/mihirkk23/nfl_predictor, MASTER_DATA.csv). It is half of
  the first. V1's 14.5 and ESPN's ~11 are on THIS scale.

V1 also counted "accuracy points": games whose averaged error is under 10. Its
README says "<= 10", but its published charts only reproduce with a strict "<".

Usage (from the repo root, after train.py):
    python src/model/evaluate.py
"""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch

from src.data.clean_and_engineer import RAW_DIR
from src.data.constants import TEAM_MAP
from src.model.dataset import get_dataloaders, inverse_transform_predictions
from src.model.extract_targets import BOX_STATS, BOX_TARGETS, SCORE_TARGETS
from src.model.gru_model import load_checkpoint
from src.model.prepare_nn_data import PROCESSED
from src.model.train import CHECKPOINT

REPORT = PROCESSED / "v2_eval_report.json"
BENCHMARKS = Path(__file__).resolve().parents[2] / "data" / "benchmarks"
V1_DATA = BENCHMARKS / "v1_master_data.csv"
EARLIER = {name: BENCHMARKS / f"{name}_test_predictions.csv"
           for name in ("phase3_5", "phase3")}  # frozen predictions, newest first
V1_THRESHOLD = 10  # an averaged error strictly below this earns V1's point
V1_SEASON, V1_WEEK = 2025, 11
V1_COLUMNS = ["week", "matchup", "pred_away", "pred_home", "actual_away",
              "actual_home", "total_error", "margin_error", "combined", "who", "win"]


def score_metrics(predicted: np.ndarray, actual: np.ndarray) -> dict:
    """Metrics for (games, 2) arrays of [home, away] points.

    Level games have no winner and are left out of win accuracy; a predicted
    pick'em counts as half right.
    """
    predicted, actual = np.asarray(predicted, float), np.asarray(actual, float)
    error = predicted - actual
    margin = error[:, 0] - error[:, 1]
    total = error[:, 0] + error[:, 1]
    actual_margin = actual[:, 0] - actual[:, 1]
    predicted_margin = predicted[:, 0] - predicted[:, 1]
    decided = actual_margin != 0
    hits = np.where(
        predicted_margin == 0, 0.5,
        np.sign(predicted_margin) == np.sign(actual_margin))[decided]

    mae = {"margin": np.abs(margin).mean(), "total": np.abs(total).mean(),
           "home": np.abs(error[:, 0]).mean(), "away": np.abs(error[:, 1]).mean()}
    averaged = (np.abs(margin) + np.abs(total)) / 2
    metrics = {
        "games": len(actual),
        "win_accuracy": 100 * hits.mean() if len(hits) else float("nan"),
        "combined_error": mae["margin"] + mae["total"],
        "combined_error_variants": {
            "margin_plus_total": mae["margin"] + mae["total"],
            "mean_of_margin_and_total": (mae["margin"] + mae["total"]) / 2,
            "home_plus_away": mae["home"] + mae["away"],
            "margin_only": mae["margin"],
        },
        "v1_combined_error": averaged.mean(),
        "v1_within_10": 100 * (averaged < V1_THRESHOLD).mean(),
        "margin_mae": mae["margin"], "total_mae": mae["total"],
        "home_score_mae": mae["home"], "away_score_mae": mae["away"],
        "score_mae": np.abs(error).mean(),
        "margin_rmse": np.sqrt((margin ** 2).mean()),
        "total_rmse": np.sqrt((total ** 2).mean()),
        "score_rmse": np.sqrt((error ** 2).mean()),
    }
    return _plain(metrics)


def _plain(value):
    """numpy scalars -> JSON-friendly floats."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return float(value) if isinstance(value, np.floating) else value


def vegas_scores(game_ids, schedules: pd.DataFrame) -> np.ndarray:
    """Implied [home, away] points from the closing spread and total."""
    lines = schedules.set_index("game_id").loc[list(game_ids)]
    spread = lines["spread_line"].to_numpy(float)  # positive = home favoured
    total = lines["total_line"].to_numpy(float)
    return np.column_stack([(total + spread) / 2, (total - spread) / 2])


@torch.no_grad()
def predict_split(model, loader, scalers):
    """(scores, box) in real units for every game, in the loader's order."""
    scores, boxes = [], []
    for batch in loader:
        score, box = inverse_transform_predictions(
            *model(batch["home_seq"], batch["away_seq"], batch["context"]), scalers)
        scores.append(score)
        boxes.append(box)
    return torch.cat(scores).numpy(), torch.cat(boxes).numpy()


def box_metrics(predicted, actual, train_mean) -> dict:
    """MAE per stat over both teams, beside guessing the training average."""
    n = len(BOX_STATS)
    return {
        stat: {
            "mae": float(np.abs(predicted[:, [i, i + n]] - actual[:, [i, i + n]]).mean()),
            "constant_guess_mae": float(
                np.abs(train_mean[[i, i + n]] - actual[:, [i, i + n]]).mean()),
        }
        for i, stat in enumerate(BOX_STATS)}


def td_consistency(scores, box) -> dict:
    """How points compare with 7 x (passing + rushing touchdowns), per team.

    Real games leave a positive gap, mostly field goals, so the predicted gap
    should look like the actual one.
    """
    n = len(BOX_STATS)
    touchdowns = [BOX_STATS.index("pass_tds"), BOX_STATS.index("rush_tds")]
    td_points = 7 * np.column_stack(
        [box[:, [i + side * n for i in touchdowns]].sum(axis=1)
         for side in (0, 1)])
    gap = (scores - td_points).ravel()
    return {
        "mean_gap": float(gap.mean()),
        "mean_abs_gap": float(np.abs(gap).mean()),
        "correlation": float(np.corrcoef(scores.ravel(), td_points.ravel())[0, 1]),
    }


def load_v1_games(path=V1_DATA) -> pd.DataFrame:
    """V1's master sheet: each forecaster's prediction for each 2025 game.

    "AI MODEL V2" and "V3" in it are later Gemini versions, not this project.
    """
    games = pd.read_csv(path)
    games.columns = V1_COLUMNS
    teams = games["matchup"].str.split("@", expand=True).apply(lambda c: c.str.strip())
    codes = {**TEAM_MAP, "LAR": "LA"}
    games["away"], games["home"] = teams[0].replace(codes), teams[1].replace(codes)
    return games


def v1_comparison(meta, guesses, actual, weeks=(V1_WEEK,)) -> dict:
    """V1, the analysts and this project's models on the games V1 covered.

    Each ESPN analyst is scored alone and "espn_average" is the mean of their
    figures, which is how V1's README arrives at ~11.
    """
    sheet = load_v1_games()
    sheet = sheet[sheet["week"].isin(weeks)]
    row_of = {(meta["week"][i], meta["home_team"][i], meta["away_team"][i]): i
              for i in range(len(meta["game_id"])) if meta["season"][i] == V1_SEASON}
    out, rows = {}, None
    for who, picks in sheet.groupby("who", sort=False):
        mine = [row_of[key] for key in zip(picks["week"], picks["home"], picks["away"])]
        if not np.array_equal(picks[["actual_home", "actual_away"]], actual[mine]):
            raise ValueError(f"{who}: V1's final scores differ from ours")
        if who == "AI MODEL V1":
            rows = mine
        elif who.startswith("AI MODEL"):
            continue
        out[who] = score_metrics(picks[["pred_home", "pred_away"]], actual[mine])
    espn = [m for who, m in out.items() if who.endswith("ESPN")]
    out["espn_average"] = {
        k: float(np.mean([m[k] for m in espn])) for k in espn[0]
        if k != "combined_error_variants"}
    for name, values in guesses.items():
        out[name] = score_metrics(values[rows], actual[rows])
    return {"weeks": list(weeks), "games": [meta["game_id"][i] for i in rows],
            "metrics": out}


def paired_difference(new, old, actual, draws=5000) -> dict:
    """How much ``new`` lowers the combined error against ``old``, game by game.

    The 95% interval comes from resampling games.
    """
    def combined(predicted):
        error = predicted - actual
        return np.abs(error[:, 0] - error[:, 1]) + np.abs(error.sum(axis=1))

    gain = combined(old) - combined(new)
    rng = np.random.default_rng(0)
    means = gain[rng.integers(0, len(gain), (draws, len(gain)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"improvement": float(gain.mean()), "low": float(low), "high": float(high)}


def week_table(meta, predicted, actual, season, week) -> list:
    rows = []
    for i, game_id in enumerate(meta["game_id"]):
        if meta["season"][i] != season or meta["week"][i] != week:
            continue
        (ph, pa), (ah, aa) = predicted[i], actual[i]
        rows.append({
            "game_id": game_id, "home": meta["home_team"][i],
            "away": meta["away_team"][i],
            "pred_home": float(ph), "pred_away": float(pa),
            "actual_home": int(ah), "actual_away": int(aa),
            "winner_correct": None if ah == aa else bool((ph > pa) == (ah > aa)),
            "margin_error": float(abs((ph - pa) - (ah - aa))),
            "total_error": float(abs((ph + pa) - (ah + aa))),
        })
    return rows


def build_report(checkpoint_path=CHECKPOINT) -> dict:
    model, checkpoint = load_checkpoint(checkpoint_path)
    train_loader, _, test_loader, scalers, schema = get_dataloaders(
        seq_len=checkpoint["seq_len"])
    if checkpoint["team_features"] != schema["team_features"]:
        raise ValueError("checkpoint was trained on other features: rerun train.py")

    test = test_loader.dataset
    meta = test.meta
    actual_score = test.tensors["y_score_raw"].numpy()
    actual_box = test.tensors["y_box_raw"].numpy()
    pred_score, pred_box = predict_split(model, test_loader, scalers)

    schedules = pd.read_parquet(RAW_DIR / "schedules.parquet")
    train_mean_score = train_loader.dataset.tensors["y_score_raw"].mean(0).numpy()
    train_mean_box = train_loader.dataset.tensors["y_box_raw"].mean(0).numpy()
    earlier = {name: pd.read_csv(path).set_index("game_id").loc[meta["game_id"]]
               for name, path in EARLIER.items()}
    before = {name: table[SCORE_TARGETS].to_numpy() for name, table in earlier.items()}
    guesses = {
        "v2_phase4c": pred_score,
        **{f"v2_{name}": scores for name, scores in before.items()},
        "vegas_closing_line": vegas_scores(meta["game_id"], schedules),
        "constant_train_mean": np.tile(train_mean_score, (len(actual_score), 1)),
    }

    def compare(mask):
        return {name: score_metrics(values[mask], actual_score[mask])
                for name, values in guesses.items()}

    box = box_metrics(pred_box, actual_box, train_mean_box)
    for name, table in earlier.items():
        for stat, old in box_metrics(
                table[BOX_TARGETS].to_numpy(), actual_box, train_mean_box).items():
            box[stat][f"{name}_mae"] = old["mae"]
    seasons = np.array(meta["season"])
    return {
        "checkpoint": {"hyperparameters": checkpoint["hyperparameters"],
                       "best_epoch": checkpoint["best_epoch"],
                       "best_val": checkpoint["best_val"]},
        "test": compare(np.ones(len(seasons), bool)),
        "by_season": {str(s): compare(seasons == s) for s in sorted(set(seasons))},
        "improvement_on": {name: paired_difference(pred_score, scores, actual_score)
                           for name, scores in before.items()},
        "v1_week_11": v1_comparison(meta, guesses, actual_score),
        "v1_weeks_11_to_13": v1_comparison(
            meta, guesses, actual_score, weeks=(11, 12, 13)),
        "week_11_games": week_table(
            meta, pred_score, actual_score, V1_SEASON, V1_WEEK),
        "box_score": box,
        "score_td_consistency": {
            "predicted": td_consistency(pred_score, pred_box),
            "actual": td_consistency(actual_score, actual_box),
        },
    }


LABELS = {"v2_phase4c": "V2 Phase 4C", "v2_phase3_5": "V2 Phase 3.5",
          "v2_phase3": "V2 Phase 3",
          "vegas_closing_line": "Vegas close",
          "constant_train_mean": "Constant guess", "espn_average": "ESPN average"}


def _comparison(title, metrics):
    print(f"\n{title}")
    print(f"  {'':34s}" + "".join(f"{LABELS[n]:>16s}" for n in metrics))
    rows = [("Win accuracy (%)", "win_accuracy"),
            ("Combined error (margin + total)", "combined_error"),
            ("V1 formula (half of the above)", "v1_combined_error"),
            ("Games with V1 error under 10 (%)", "v1_within_10"),
            ("  home MAE + away MAE", ("home_plus_away",)),
            ("Spread (margin) MAE", "margin_mae"), ("Spread RMSE", "margin_rmse"),
            ("Total points MAE", "total_mae"), ("Total points RMSE", "total_rmse"),
            ("Home score MAE", "home_score_mae"),
            ("Away score MAE", "away_score_mae"), ("Score RMSE", "score_rmse")]
    for label, key in rows:
        values = [m["combined_error_variants"][key[0]] if isinstance(key, tuple)
                  else m[key] for m in metrics.values()]
        print(f"  {label:34s}" + "".join(f"{v:16.2f}" for v in values))


def _v1_table(title, comparison):
    print(f"\n{title} ({len(comparison['games'])} games)")
    print(f"  {'':18s}{'V1 formula':>12s}{'win score':>11s}{'error < 10':>12s}"
          f"{'margin':>9s}{'total':>9s}")
    for name, m in comparison["metrics"].items():
        print(f"  {LABELS.get(name, name):18s}{m['v1_combined_error']:12.2f}"
              f"{m['win_accuracy']:10.1f}%{m['v1_within_10']:11.1f}%"
              f"{m['margin_mae']:9.2f}{m['total_mae']:9.2f}")


def print_report(report):
    games = report["test"]["v2_phase4c"]["games"]
    _comparison(f"V2 BENCHMARK SUMMARY - test 2024-2025 ({games} games)",
                report["test"])
    for season, metrics in report["by_season"].items():
        _comparison(f"Season {season} ({metrics['v2_phase4c']['games']} games)", metrics)
    for name, gain in report["improvement_on"].items():
        print(f"\nCombined error, {name} minus this model: {gain['improvement']:.2f} "
              f"(95% interval {gain['low']:.2f} to {gain['high']:.2f})")

    print("\nV1 formula: mean of (|margin error| + |total error|) / 2")
    _v1_table("V1's Week 11, 2025 slate", report["v1_week_11"])
    _v1_table("V1's Weeks 11-13, 2025", report["v1_weeks_11_to_13"])

    print("\nWeek 11, 2025 (away at home; points shown away-home)")
    print(f"  {'game':14s}{'predicted':>14s}{'actual':>10s}{'winner':>8s}"
          f"{'margin err':>12s}{'total err':>11s}")
    for g in report["week_11_games"]:
        mark = {True: "yes", False: "NO", None: "tie"}[g["winner_correct"]]
        print(f"  {g['away'] + ' @ ' + g['home']:14s}"
              f"{g['pred_away']:8.1f}-{g['pred_home']:4.1f} "
              f"{g['actual_away']:6d}-{g['actual_home']:<3d}{mark:>6s}"
              f"{g['margin_error']:12.1f}{g['total_error']:11.1f}")

    print("\nBox score MAE per team (test)")
    for stat, values in report["box_score"].items():
        print(f"  {stat:12s}{values['mae']:8.2f}   Phase 3.5 {values['phase3_5_mae']:.2f}"
              f"   constant guess {values['constant_guess_mae']:.2f}")
    print("\nScore minus 7 x (pass TD + rush TD), per team")
    for name, values in report["score_td_consistency"].items():
        print(f"  {name:10s} mean {values['mean_gap']:5.2f}  mean abs "
              f"{values['mean_abs_gap']:5.2f}  correlation {values['correlation']:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    report = build_report(args.checkpoint)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_report(report)
    print(f"-> {args.report}")


if __name__ == "__main__":
    main()

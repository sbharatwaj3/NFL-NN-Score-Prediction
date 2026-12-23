"""Benchmark the trained GRU on the held-out 2024-2025 test seasons.

V1's code is not in this repo, so its "combined error" formula is unconfirmed.
The headline ``combined_error`` follows CLAUDE.md (spread error plus point
differential error), read here as mean |margin error| + mean |total points
error|. The other plausible readings are reported beside it, and every one is
also computed for the Vegas closing line and a constant guess on the same games.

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
from src.model.dataset import get_dataloaders, inverse_transform_predictions
from src.model.extract_targets import BOX_STATS
from src.model.gru_model import load_checkpoint
from src.model.prepare_nn_data import PROCESSED
from src.model.train import CHECKPOINT

REPORT = PROCESSED / "v2_eval_report.json"
V1_COMBINED_ERROR, ESPN_COMBINED_ERROR = 14.5, 11.0
PRIMARY = "margin_plus_total"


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
    guesses = {
        "v2_gru": pred_score,
        "vegas_closing_line": vegas_scores(meta["game_id"], schedules),
        "constant_train_mean": np.tile(train_mean_score, (len(actual_score), 1)),
    }

    def compare(mask):
        return {name: score_metrics(values[mask], actual_score[mask])
                for name, values in guesses.items()}

    seasons, weeks = np.array(meta["season"]), np.array(meta["week"])
    week_11 = (seasons == 2025) & (weeks == 11)
    return {
        "checkpoint": {"hyperparameters": checkpoint["hyperparameters"],
                       "best_epoch": checkpoint["best_epoch"],
                       "best_val": checkpoint["best_val"]},
        "benchmarks": {
            "v1_combined_error": V1_COMBINED_ERROR,
            "espn_combined_error": ESPN_COMBINED_ERROR,
            "primary_definition": PRIMARY,
            "comparable_to_v1": False,
            "note": "V1's formula, games and averaging are not in this repo. "
                    "Do not compare combined_error with 14.5 until confirmed.",
        },
        "test": compare(np.ones(len(seasons), bool)),
        "by_season": {str(s): compare(seasons == s) for s in sorted(set(seasons))},
        "week_11_2025": {
            "metrics": compare(week_11) if week_11.any() else {},
            "games": week_table(meta, pred_score, actual_score, 2025, 11),
        },
        "box_score": box_metrics(pred_box, actual_box, train_mean_box),
        "score_td_consistency": {
            "predicted": td_consistency(pred_score, pred_box),
            "actual": td_consistency(actual_score, actual_box),
        },
    }


LABELS = {"v2_gru": "V2 GRU", "vegas_closing_line": "Vegas close",
          "constant_train_mean": "Constant guess"}


def _comparison(title, metrics):
    print(f"\n{title}")
    print(f"  {'':34s}" + "".join(f"{LABELS[n]:>16s}" for n in metrics))
    rows = [("Win accuracy (%)", "win_accuracy"),
            ("Combined error (margin + total)", "combined_error"),
            ("  mean of margin and total", ("mean_of_margin_and_total",)),
            ("  home MAE + away MAE", ("home_plus_away",)),
            ("Spread (margin) MAE", "margin_mae"), ("Spread RMSE", "margin_rmse"),
            ("Total points MAE", "total_mae"), ("Total points RMSE", "total_rmse"),
            ("Home score MAE", "home_score_mae"),
            ("Away score MAE", "away_score_mae"), ("Score RMSE", "score_rmse")]
    for label, key in rows:
        values = [m["combined_error_variants"][key[0]] if isinstance(key, tuple)
                  else m[key] for m in metrics.values()]
        print(f"  {label:34s}" + "".join(f"{v:16.2f}" for v in values))


def print_report(report):
    games = report["test"]["v2_gru"]["games"]
    _comparison(f"V2 BENCHMARK SUMMARY - test 2024-2025 ({games} games)",
                report["test"])
    for season, metrics in report["by_season"].items():
        _comparison(f"Season {season} ({metrics['v2_gru']['games']} games)", metrics)

    week = report["week_11_2025"]
    if week["games"]:
        print("\nWeek 11, 2025 (away at home; points shown away-home)")
        print(f"  {'game':14s}{'predicted':>14s}{'actual':>10s}{'winner':>8s}"
              f"{'margin err':>12s}{'total err':>11s}")
        for g in week["games"]:
            mark = {True: "yes", False: "NO", None: "tie"}[g["winner_correct"]]
            print(f"  {g['away'] + ' @ ' + g['home']:14s}"
                  f"{g['pred_away']:8.1f}-{g['pred_home']:4.1f} "
                  f"{g['actual_away']:6d}-{g['actual_home']:<3d}{mark:>6s}"
                  f"{g['margin_error']:12.1f}{g['total_error']:11.1f}")
        _comparison("Week 11, 2025 totals", week["metrics"])

    print("\nBox score MAE per team (test)")
    for stat, values in report["box_score"].items():
        print(f"  {stat:12s}{values['mae']:8.2f}   constant guess "
              f"{values['constant_guess_mae']:.2f}")
    print("\nScore minus 7 x (pass TD + rush TD), per team")
    for name, values in report["score_td_consistency"].items():
        print(f"  {name:10s} mean {values['mean_gap']:5.2f}  mean abs "
              f"{values['mean_abs_gap']:5.2f}  correlation {values['correlation']:.2f}")
    benchmarks = report["benchmarks"]
    print(f"\nReference: V1 {benchmarks['v1_combined_error']}, ESPN "
          f"~{benchmarks['espn_combined_error']} combined error.\n"
          f"{benchmarks['note']}")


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

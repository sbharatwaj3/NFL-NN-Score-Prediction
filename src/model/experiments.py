"""Phase 3.5 controlled experiments, compared on the 2023 validation season only.

The 2024-2025 test seasons are dropped as soon as the data is loaded. Every
network is trained with several seeds because one seed moves the result about as
much as most ideas do. "Loss" is the Huber loss on scaled home and away scores
(or box stats), whatever the network was trained on.

Usage (from the repo root, after prepare_nn_data.py):
    python src/model/experiments.py [--seeds 3] [--workers 6]
    python src/model/experiments.py --confirm    # finalists, five unused seeds
    python src/model/experiments.py --roster     # Phase 4C: roster-quality inputs

The first two rounds were run on Phase 3.5's inputs, so their saved rows cannot be
reproduced with today's; ``--roster`` writes phase4c_experiments.json instead.

The two "phase3" rows need Phase 3's own inputs in data/processed/phase3/ and are
skipped without them.
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from src.model.evaluate import score_metrics
from src.model.extract_targets import BOX_STATS
from src.model.prepare_nn_data import PROCESSED, SPLITS
from src.model.train import HUBER, fit, predict

OUTPUT = PROCESSED / "phase3_5_experiments.json"
OLD_SPLITS = {"phase3": PROCESSED / "phase3" / "nn_splits.pt",
              "phase3_5": PROCESSED / "phase3_5_splits.pt"}
RIDGE_ALPHAS = (30, 100, 300, 1000, 3000)

PHASE3 = dict(hidden_dim=128, dropout=0.2, lr=1e-3, weight_decay=1e-2,
              score_weight=0.7, schedule="plateau", monitor="score_loss")
TUNED = dict(PHASE3, hidden_dim=64, dropout=0.35, lr=5e-4, weight_decay=5e-2,
             score_weight=0.5, schedule="cosine", monitor="loss")
# (experiment, idea, splits, parameters)
RUNS = [
    ("0 reference", "Phase 3 network, Phase 3 features", "phase3", PHASE3),
    ("1 features", "Phase 3 network, new features", "new", PHASE3),
    *(("2 regularise", f"hidden {h}, dropout {d}, {round(100 * w)}/{round(100 - 100 * w)}",
       "new", dict(TUNED, hidden_dim=h, dropout=d, score_weight=w))
      for h, d, w in ((32, 0.3, 0.5), (64, 0.35, 0.5), (96, 0.4, 0.5),
                      (32, 0.3, 0.6), (64, 0.35, 0.6), (96, 0.4, 0.6))),
    *(("3 architecture", f"hidden 64 + {name}", "new", dict(TUNED, **change))
      for name, change in (
          ("attention pooling", dict(pooling="attention")),
          ("context skip", dict(context_skip=True)),
          ("margin/total outputs", dict(margin_total=True)),
          ("separate box head", dict(box_hidden=32)),
          ("TD consistency loss", dict(consistency_weight=0.1)),
          ("attention + skip + margin/total", dict(
              pooling="attention", context_skip=True, margin_total=True)))),
]
# The finalists again with seeds the first round never saw, so a lucky seed cannot
# win, and the tuned network on the old features, to separate the two effects.
MARGIN_TOTAL = dict(TUNED, margin_total=True)
CONFIRM = [
    ("6 confirm", "hidden 64 + margin/total, new features", "new", MARGIN_TOTAL),
    ("6 confirm", "hidden 96 + margin/total, new features", "new",
     dict(MARGIN_TOTAL, hidden_dim=96, dropout=0.4)),
    ("6 confirm", "hidden 64 + margin/total, Phase 3 features", "phase3", MARGIN_TOTAL),
]
# Phase 4C: does knowing how good the players are help? Same network, same seeds.
ROSTER = [
    ("7 roster", "Phase 3.5 inputs", "phase3_5", MARGIN_TOTAL),
    ("7 roster", "+ roster quality", "new", MARGIN_TOTAL),
    ("7 roster", "+ roster quality, dropout 0.45", "new", dict(MARGIN_TOTAL, dropout=0.45)),
]
ROSTER_OUTPUT = PROCESSED / "phase4c_experiments.json"
CONFIRM_SEEDS = (10, 11, 12, 13, 14)
CONFIRM_RIDGE = 1000


def load_splits(which) -> dict:
    """Train and validation only."""
    splits = torch.load(OLD_SPLITS.get(which, SPLITS), weights_only=True)
    return {name: splits[name] for name in ("train", "val")}


def summarise(score, box, splits) -> dict:
    """Validation metrics for scaled predictions."""
    val, train = splits["val"], splits["train"]
    score, box = (torch.as_tensor(p, dtype=torch.float32) for p in (score, box))
    raw = {}
    for name, values in (("score", score), ("box", box)):
        target = train[f"y_{name}_raw"].double()
        raw[name] = (values.double() * target.std(0, unbiased=False)
                     + target.mean(0)).numpy()
    metrics = score_metrics(raw["score"], val["y_score_raw"].numpy())
    n = len(BOX_STATS)
    errors = np.abs(raw["box"] - val["y_box_raw"].numpy()).mean(axis=0)
    return {
        "score_loss": HUBER(score, val["y_score"]).item(),
        "box_loss": HUBER(box, val["y_box"]).item(),
        **{k: metrics[k] for k in ("win_accuracy", "combined_error", "margin_mae",
                                   "total_mae")},
        **{f"{stat}_mae": float((errors[i] + errors[i + n]) / 2)
           for i, stat in enumerate(BOX_STATS)},
    }


def run_one(job):
    index, seed, which, params = job
    torch.set_num_threads(1)
    splits = load_splits(which)
    model, record = fit(dict(params, seed=seed), splits)
    score, box = predict(model, splits["val"])
    return index, seed, record["best_epoch"], score.numpy(), box.numpy()


def run_tabular(name):
    """Validation predictions of a model that sees only the flat context."""
    torch.set_num_threads(1)
    splits = load_splits("new")
    x, x_val = (splits[s]["context"].numpy() for s in ("train", "val"))
    y = torch.cat([splits["train"]["y_score"], splits["train"]["y_box"]], 1).numpy()
    if name.startswith("ridge"):
        out = Ridge(alpha=float(name.split()[1])).fit(x, y).predict(x_val)
    else:
        out = np.column_stack([HistGradientBoostingRegressor(
            learning_rate=0.03, max_iter=150, max_leaf_nodes=8,
            min_samples_leaf=40, l2_regularization=10.0, random_state=0,
        ).fit(x, column).predict(x_val) for column in y.T])
    return name, out[:, :2], out[:, 2:]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--confirm", action="store_true",
                        help="run the finalists and add them to the results")
    parser.add_argument("--roster", action="store_true",
                        help="run the Phase 4C comparison instead")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    args.output = args.output or (ROSTER_OUTPUT if args.roster else OUTPUT)
    chosen = ROSTER if args.roster else CONFIRM if args.confirm else RUNS
    args.confirm = args.confirm or args.roster
    started = time.time()
    seeds = CONFIRM_SEEDS if args.confirm else range(args.seeds)
    plan = [run for run in chosen
            if run[2] not in OLD_SPLITS or OLD_SPLITS[run[2]].exists()]
    jobs = [(i, seed, *plan[i][2:]) for seed in seeds for i in range(len(plan))]
    tabular = ([f"ridge {CONFIRM_RIDGE}"] if args.confirm else
               [f"ridge {a}" for a in RIDGE_ALPHAS] + ["gradient boosting"])
    with mp.get_context("spawn").Pool(args.workers) as pool:
        trees = pool.map_async(run_tabular, tabular, chunksize=1)
        done = pool.map(run_one, jobs, chunksize=1)
        flat = {name: (score, box) for name, score, box in trees.get()}

    new, rows, means = load_splits("new"), [], {}

    def add(experiment, idea, runs, epochs=None, seed_mean=None):
        each = [summarise(*run, new) for run in runs]
        row = {"experiment": experiment, "idea": idea,
               **{k: float(np.mean([e[k] for e in each])) for k in each[0]},
               "score_loss_sd": float(np.std([e["score_loss"] for e in each])),
               "box_loss_sd": float(np.std([e["box_loss"] for e in each])),
               "epochs": epochs}
        if seed_mean is not None:
            row["seed_average"] = summarise(*seed_mean, new)
        rows.append(row)

    for i, (experiment, idea, _, _) in enumerate(plan):
        mine = [d for d in done if d[0] == i]
        runs = [(d[3], d[4]) for d in mine]
        means[idea] = tuple(np.mean([r[part] for r in runs], axis=0) for part in (0, 1))
        add(experiment, idea, runs, [d[2] for d in mine], means[idea])
    if not args.confirm:
        for name in tabular:
            add("4 tabular", name, [flat[name]])
    best_ridge = min((n for n in tabular if n.startswith("ridge")),
                     key=lambda n: sum(summarise(*flat[n], new)[k]
                                       for k in ("score_loss", "box_loss")))
    inputs = {idea: which for _, idea, which, _ in plan}
    networks = [r for r in rows if r["experiment"][0] in "2367"
                and inputs[r["idea"]] == "new"]
    networks.sort(key=lambda r: r["seed_average"]["score_loss"]
                  + r["seed_average"]["box_loss"])
    for row in networks[:3]:
        for weight in (0.25, 0.5, 0.75):
            blend = tuple((1 - weight) * means[row["idea"]][p]
                          + weight * flat[best_ridge][p] for p in (0, 1))
            add(plan[0][0] if args.confirm else "5 ensemble", f"{row['idea']} (seed avg) + {weight:g} x {best_ridge}",
                [blend])

    result = {"split": "2023 validation", "rows": [], "parameters": {}}
    if args.confirm and args.output.exists():
        result = json.loads(args.output.read_text(encoding="utf-8"))
        result["rows"] = [r for r in result["rows"] if r["experiment"] != "6 confirm"]
    result["rows"] += rows
    result["parameters"].update({idea: p for _, idea, _, p in plan})
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print_table(rows)
    print(f"{time.time() - started:.0f}s -> {args.output}")


def print_table(rows):
    print(f"{'experiment':15s}{'idea':66s}{'score':>8s}{'sd':>7s}{'box':>8s}"
          f"{'sd':>7s}{'win%':>6s}{'comb':>7s}{'marg':>7s}{'total':>7s}  epochs"
          "   | seed avg: score, box, comb")
    for r in rows:
        line = (f"{r['experiment']:15s}{r['idea'][:65]:66s}{r['score_loss']:8.4f}"
                f"{r['score_loss_sd']:7.4f}{r['box_loss']:8.4f}{r['box_loss_sd']:7.4f}"
                f"{r['win_accuracy']:6.1f}{r['combined_error']:7.2f}"
                f"{r['margin_mae']:7.2f}{r['total_mae']:7.2f}  {r['epochs'] or ''}")
        if "seed_average" in r:
            s = r["seed_average"]
            line += f" | {s['score_loss']:.4f} {s['box_loss']:.4f} {s['combined_error']:.2f}"
        print(line)


if __name__ == "__main__":
    main()

"""Train the final score and box-score model.

The model is an average of several GRUs that differ only in their random seed,
blended with a ridge regression on the matchup context (``FINAL``). The choice
was made on 2023 by experiments.py. Train is 2015-2022 and early stopping watches
2023; the 2024-2025 test seasons are never used here.

Usage (from the repo root, after prepare_nn_data.py):
    python src/model/train.py [--workers 5]
"""

import argparse
import copy
import json
import multiprocessing as mp
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from src.model.dataset import inverse_transform_predictions, load_scalers
from src.model.extract_targets import BOX_STATS, POST_STATS
from src.model.gru_model import BlendedPredictor, NFLHybridGRU
from src.model.prepare_nn_data import (
    MASTER, PROCESSED, SCHEMA, SPLIT_SEASONS, SPLITS)

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "gru_best.pt"
HISTORY = PROCESSED / "training_history.json"

# The winner of ``experiments.py --roster`` on 2023.
FINAL = dict(params=dict(margin_total=True, dropout=0.45), seeds=[10, 11, 12, 13, 14],
             linear_weight=0.5, linear_alpha=1000.0)
MAX_GRAD_NORM = 1.0
HUBER = nn.HuberLoss(delta=1.0)
INPUTS = ("home_seq", "away_seq", "context")
TARGETS = ("y_score", "y_box")
MODEL_OPTIONS = ("hidden_dim", "dropout", "pooling", "context_skip",
                 "margin_total", "box_hidden")
# Anything an experiment does not set.
DEFAULTS = dict(
    hidden_dim=64, dropout=0.35, lr=5e-4, weight_decay=5e-2, batch_size=64,
    epochs=80, patience=15, lr_patience=5, warmup=5, score_weight=0.5,
    consistency_weight=0.0, schedule="cosine", monitor="loss", seed=0,
    pooling="last", context_skip=False, margin_total=False, box_hidden=0)


def multitask_loss(pred_score, pred_box, y_score, y_box,
                   score_weight=0.7, box_weight=0.3):
    """Return (weighted loss, score loss, box loss)."""
    score = HUBER(pred_score, y_score)
    box = HUBER(pred_box, y_box)
    return score_weight * score + box_weight * box, score, box


def margin_total_loss(pred_score, y_score, score_scale):
    """Huber loss on margin and total instead of on home and away points."""
    scale = torch.as_tensor(score_scale, dtype=pred_score.dtype)
    error = (pred_score - y_score) * scale
    spread = scale.square().sum().sqrt()
    combined = torch.stack([error[:, 0] - error[:, 1], error[:, 0] + error[:, 1]], 1)
    return HUBER(combined / spread, torch.zeros_like(combined))


def consistency_loss(pred_score, pred_box, units):
    """Penalise points that disagree with 7 x (passing + rushing touchdowns).

    ``units`` = (score mean, score scale, box mean, box scale, usual gap). The
    usual gap, mostly field goals, is the training average.
    """
    score_mean, score_scale, box_mean, box_scale, gap = units
    points = pred_score * score_scale + score_mean
    box = pred_box * box_scale + box_mean
    n = len(BOX_STATS)
    passing, rushing = BOX_STATS.index("pass_tds"), BOX_STATS.index("rush_tds")
    touchdowns = torch.stack(
        [box[:, side * n + passing] + box[:, side * n + rushing] for side in (0, 1)], 1)
    return HUBER((points - 7 * touchdowns - gap) / score_scale, torch.zeros_like(points))


def target_units(train: dict):
    score, box = train["y_score_raw"], train["y_box_raw"]
    n = len(BOX_STATS)
    passing, rushing = BOX_STATS.index("pass_tds"), BOX_STATS.index("rush_tds")
    touchdowns = torch.stack(
        [box[:, side * n + passing] + box[:, side * n + rushing] for side in (0, 1)], 1)
    return (score.mean(0), score.std(0, unbiased=False), box.mean(0),
            box.std(0, unbiased=False), (score - 7 * touchdowns).mean(0))


def train_step(model, batch, optimizer, device, score_weight=0.7,
               box_weight=0.3, max_norm=MAX_GRAD_NORM, extra_loss=None):
    """One clipped update. Returns (loss, gradient norm before clipping).

    ``extra_loss(pred_score, pred_box, y_score)`` returns (score loss or None to
    keep the usual one, a term to add).
    """
    model.train()
    optimizer.zero_grad()
    pred_score, pred_box = model(*(batch[k].to(device) for k in INPUTS))
    y_score, y_box = (batch[k].to(device) for k in TARGETS)
    loss, _, box = multitask_loss(
        pred_score, pred_box, y_score, y_box, score_weight, box_weight)
    if extra_loss is not None:
        score, added = extra_loss(pred_score, pred_box, y_score)
        if score is not None:
            loss = score_weight * score + box_weight * box
        loss = loss + added
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
    optimizer.step()
    return loss.item(), norm.item()


@torch.no_grad()
def predict(model, split):
    """Scaled (score, box) predictions for a whole split."""
    model.eval()
    return model(*(split[k] for k in INPUTS))


def _scheduler(optimizer, params):
    if params["schedule"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=params["lr_patience"])
    warmup, epochs = params["warmup"], params["epochs"]

    def factor(epoch):
        if epoch < warmup:
            return (epoch + 1) / (warmup + 1)
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def fit(params: dict, splits: dict):
    """Train one network on ``splits["train"]``, stopping early on ``["val"]``.

    Returns (best model, record). ``params`` overrides ``DEFAULTS``; ``monitor``
    is the validation figure that picks the epoch: "loss" (weighted), or
    "score_loss" alone as in Phase 3.
    """
    params = {**DEFAULTS, **params}
    torch.manual_seed(params["seed"])
    train, val = splits["train"], splits["val"]
    units = target_units(train)
    model = NFLHybridGRU(
        train["home_seq"].shape[2], train["context"].shape[1],
        score_dim=train["y_score"].shape[1], box_dim=train["y_box"].shape[1],
        score_scale=units[1].tolist(), **{k: params[k] for k in MODEL_OPTIONS})
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    scheduler = _scheduler(optimizer, params)
    weights = params["score_weight"], 1 - params["score_weight"]

    def extra(pred_score, pred_box, y_score):
        score = (margin_total_loss(pred_score, y_score, units[1])
                 if params["margin_total"] else None)
        added = (params["consistency_weight"] * consistency_loss(
            pred_score, pred_box, units) if params["consistency_weight"] else 0.0)
        return score, added

    games = len(train["context"])
    best, epochs, stale = None, [], 0
    for epoch in range(1, params["epochs"] + 1):
        losses = []
        for rows in torch.randperm(games).split(params["batch_size"]):
            batch = {k: train[k][rows] for k in INPUTS + TARGETS}
            losses.append(train_step(
                model, batch, optimizer, "cpu", *weights, extra_loss=extra)[0])
        result = multitask_loss(*predict(model, val), val["y_score"], val["y_box"],
                                *weights)
        result = dict(zip(("loss", "score_loss", "box_loss"),
                          (part.item() for part in result)))
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(*([result[params["monitor"]]]
                         if params["schedule"] == "plateau" else []))
        epochs.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "lr": lr,
                       **{f"val_{name}": value for name, value in result.items()}})
        if best is None or result[params["monitor"]] < best["val"][params["monitor"]]:
            best = {"epoch": epoch, "val": result,
                    "state": copy.deepcopy(model.state_dict())}
            stale = 0
        else:
            stale += 1
            if stale >= params["patience"]:
                break
    model.load_state_dict(best["state"])
    return model.eval(), {"hyperparameters": params, "epochs": epochs,
                          "best_epoch": best["epoch"], "best_val": best["val"]}


def fit_linear(train: dict, alpha: float):
    """Ridge from the context to all 12 scaled targets: (weight, bias)."""
    x = train["context"].double().numpy()
    y = torch.cat([train["y_score"], train["y_box"]], dim=1).double().numpy()
    ridge = Ridge(alpha=alpha).fit(x, y)
    return (torch.tensor(ridge.coef_, dtype=torch.float32),
            torch.tensor(ridge.intercept_, dtype=torch.float32))


def post_stat_coefficients(master: pd.DataFrame) -> torch.Tensor:
    """Least squares from [1, score, box score] to the four efficiency stats.

    A simulated game has no plays, so the simulator estimates these. Fit on the
    training seasons only.
    """
    games = master[master["season"].isin(SPLIT_SEASONS["train"])]
    inputs, outputs = [], []
    for side in ("home", "away"):
        x = games[[f"{side}_{stat}" for stat in ("score", *BOX_STATS)]].to_numpy(float)
        inputs.append(np.column_stack([np.ones(len(x)), x]))
        outputs.append(games[[f"{side}_{stat}" for stat in POST_STATS]].to_numpy(float))
    coefficients = np.linalg.lstsq(
        np.vstack(inputs), np.vstack(outputs), rcond=None)[0]
    return torch.tensor(coefficients)


@torch.no_grad()
def residual_covariance(model, val, scalers) -> torch.Tensor:
    """Covariance of the 12 validation errors, in points, yards and counts.

    The simulator draws its game-to-game noise from this.
    """
    score, box = inverse_transform_predictions(*predict(model, val), scalers)
    errors = torch.cat([val["y_score_raw"] - score, val["y_box_raw"] - box], dim=1)
    return torch.tensor(np.cov(errors.numpy(), rowvar=False))


def usual_qb_delta(master: pd.DataFrame) -> float:
    """Average ``qb_delta`` when a team changes quarterback, training seasons."""
    games = master[master["season"].isin(SPLIT_SEASONS["train"])]
    deltas = np.concatenate([
        games.loc[games[f"{side}_qb_out"] == 1, f"{side}_qb_delta"]
        for side in ("home", "away")])
    return float(deltas.mean())


def blend(members, train, linear_weight, linear_alpha) -> BlendedPredictor:
    model = BlendedPredictor(members, linear_weight)
    if linear_weight:
        weight, bias = fit_linear(train, linear_alpha)
        model.linear.load_state_dict({"weight": weight, "bias": bias})
    return model.eval()


def save_checkpoint(path, model, val, hyperparameters, records):
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    master = pd.read_parquet(MASTER)
    result = multitask_loss(*predict(model, val), val["y_score"], val["y_box"], 0.5, 0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "model_config": model.config,
        "hyperparameters": hyperparameters,
        "best_epoch": [r["best_epoch"] for r in records],
        "best_val": dict(zip(("loss", "score_loss", "box_loss"),
                             (part.item() for part in result))),
        "residual_cov": residual_covariance(model, val, load_scalers()),
        "post_stat_coef": post_stat_coefficients(master),
        "usual_qb_delta": usual_qb_delta(master),
        **{key: schema[key] for key in (
            "seq_len", "team_features", "context_features", "score_targets",
            "box_targets")},
    }, path)


def _train_member(params):
    torch.set_num_threads(1)
    splits = torch.load(SPLITS, weights_only=True)
    model, record = fit(params, splits)
    # Plain arrays: sharing tensors between processes is fragile on Windows.
    return ({k: v.numpy() for k, v in model.state_dict().items()},
            model.config, record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    parser.add_argument("--history", type=Path, default=HISTORY)
    args = parser.parse_args(argv)

    jobs = [{**DEFAULTS, **FINAL["params"], "seed": seed} for seed in FINAL["seeds"]]
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        trained = pool.map(_train_member, jobs, chunksize=1)
    members, records = [], []
    for state, config, record in trained:
        member = NFLHybridGRU(**config)
        member.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
        members.append(member)
        records.append(record)
        print(f"seed {record['hyperparameters']['seed']}: best epoch "
              f"{record['best_epoch']:2d} of {len(record['epochs'])}, val score loss "
              f"{record['best_val']['score_loss']:.4f}, box loss "
              f"{record['best_val']['box_loss']:.4f}")

    splits = torch.load(SPLITS, weights_only=True)
    model = blend(members, splits["train"], FINAL["linear_weight"],
                  FINAL["linear_alpha"])
    save_checkpoint(args.output, model, splits["val"],
                    {**FINAL, "params": {**DEFAULTS, **FINAL["params"]}}, records)
    args.history.parent.mkdir(parents=True, exist_ok=True)
    args.history.write_text(json.dumps({"runs": records}, indent=2), encoding="utf-8")
    saved = torch.load(args.output, weights_only=True)["best_val"]
    print(f"blend: val score loss {saved['score_loss']:.4f}, box loss "
          f"{saved['box_loss']:.4f}\n-> {args.output}\n-> {args.history}")


if __name__ == "__main__":
    main()

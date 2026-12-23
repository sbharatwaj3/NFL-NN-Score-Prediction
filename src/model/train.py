"""Train the hybrid GRU with a weighted multi-task Huber loss.

Train is 2015-2022 and early stopping watches the 2023 score loss. The 2024-2025
test seasons are never read here.

Usage (from the repo root, after prepare_nn_data.py):
    python src/model/train.py            # one configuration
    python src/model/train.py --sweep    # hidden size x learning rate, keep best
"""

import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.model.dataset import get_dataloaders, inverse_transform_predictions
from src.model.extract_targets import BOX_STATS, POST_STATS
from src.model.gru_model import NFLHybridGRU
from src.model.prepare_nn_data import MASTER, PROCESSED, SPLIT_SEASONS

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "gru_best.pt"
HISTORY = PROCESSED / "training_history.json"

SWEEP = {"hidden_dim": [64, 128], "lr": [1e-3, 5e-4]}
MAX_GRAD_NORM = 1.0
HUBER = nn.HuberLoss(delta=1.0)


def multitask_loss(pred_score, pred_box, y_score, y_box,
                   score_weight=0.7, box_weight=0.3):
    """Return (weighted loss, score loss, box loss)."""
    score = HUBER(pred_score, y_score)
    box = HUBER(pred_box, y_box)
    return score_weight * score + box_weight * box, score, box


def _forward(model, batch, device):
    return model(*(batch[k].to(device) for k in ("home_seq", "away_seq", "context")))


def train_step(model, batch, optimizer, device, score_weight=0.7,
               box_weight=0.3, max_norm=MAX_GRAD_NORM):
    """One clipped update. Returns (loss, gradient norm before clipping)."""
    model.train()
    optimizer.zero_grad()
    pred_score, pred_box = _forward(model, batch, device)
    loss = multitask_loss(
        pred_score, pred_box, batch["y_score"].to(device),
        batch["y_box"].to(device), score_weight, box_weight)[0]
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
    optimizer.step()
    return loss.item(), norm.item()


@torch.no_grad()
def evaluate_loss(model, loader, device, score_weight, box_weight) -> dict:
    model.eval()
    totals, games = np.zeros(3), 0
    for batch in loader:
        losses = multitask_loss(
            *_forward(model, batch, device), batch["y_score"].to(device),
            batch["y_box"].to(device), score_weight, box_weight)
        size = len(batch["game_id"])
        totals += size * np.array([part.item() for part in losses])
        games += size
    return dict(zip(("loss", "score_loss", "box_loss"), (totals / games).tolist()))


def fit(params: dict, device, verbose=True):
    """Train one configuration. Returns (best model, record, scalers, schema)."""
    torch.manual_seed(params["seed"])
    train_loader, val_loader, _, scalers, schema = get_dataloaders(
        batch_size=params["batch_size"], seq_len=params["seq_len"])
    model = NFLHybridGRU.from_schema(
        schema, hidden_dim=params["hidden_dim"],
        dropout=params["dropout"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=params["lr_patience"])
    weights = params["score_weight"], params["box_weight"]

    best, epochs, stale = None, [], 0
    for epoch in range(1, params["epochs"] + 1):
        losses = [train_step(model, batch, optimizer, device, *weights)[0]
                  for batch in train_loader]
        val = evaluate_loss(model, val_loader, device, *weights)
        scheduler.step(val["score_loss"])
        epochs.append({
            "epoch": epoch, "train_loss": float(np.mean(losses)),
            "lr": optimizer.param_groups[0]["lr"],
            **{f"val_{name}": value for name, value in val.items()}})
        if best is None or val["score_loss"] < best["val"]["score_loss"]:
            best = {"epoch": epoch, "val": val,
                    "state": copy.deepcopy(model.state_dict())}
            stale = 0
        else:
            stale += 1
            if stale >= params["patience"]:
                break

    model.load_state_dict(best["state"])
    record = {"hyperparameters": params, "epochs": epochs,
              "best_epoch": best["epoch"], "best_val": best["val"]}
    if verbose:
        print(f"hidden={params['hidden_dim']:<4d} lr={params['lr']:<7g} "
              f"stopped after {len(epochs):3d} epochs, best epoch "
              f"{best['epoch']:3d}: val score loss {best['val']['score_loss']:.4f}, "
              f"box loss {best['val']['box_loss']:.4f}")
    return model.eval(), record, scalers, schema


@torch.no_grad()
def residual_covariance(model, scalers, params, device) -> torch.Tensor:
    """Covariance of the 12 validation errors, in points, yards and counts.

    The simulator draws its game-to-game noise from this.
    """
    val_loader = get_dataloaders(params["batch_size"], params["seq_len"])[1]
    errors = []
    for batch in val_loader:
        score, box = inverse_transform_predictions(
            *_forward(model, batch, device), scalers)
        errors.append(torch.cat([batch["y_score_raw"] - score,
                                 batch["y_box_raw"] - box], dim=1))
    return torch.tensor(np.cov(torch.cat(errors).numpy(), rowvar=False))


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


def save_checkpoint(path, model, record, scalers, schema, device):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "model_config": model.config,
        "hyperparameters": record["hyperparameters"],
        "best_epoch": record["best_epoch"],
        "best_val": record["best_val"],
        "residual_cov": residual_covariance(
            model, scalers, record["hyperparameters"], device),
        "post_stat_coef": post_stat_coefficients(pd.read_parquet(MASTER)),
        **{key: schema[key] for key in (
            "seq_len", "team_features", "context_features", "score_targets",
            "box_targets")},
    }, path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=15,
                        help="epochs without a better val score loss before stopping")
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--score-weight", type=float, default=0.7)
    parser.add_argument("--box-weight", type=float, default=None,
                        help="default: 1 - score weight")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sweep", action="store_true",
                        help=f"try every combination of {SWEEP}")
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    parser.add_argument("--history", type=Path, default=HISTORY)
    args = parser.parse_args(argv)
    if args.box_weight is None:
        args.box_weight = round(1 - args.score_weight, 6)
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = {k: v for k, v in vars(args).items()
            if k not in ("sweep", "output", "history")}
    grid = [dict(zip(SWEEP, values)) for values in itertools.product(*SWEEP.values())
            ] if args.sweep else [{}]
    print(f"device: {device}; {len(grid)} configuration(s)")

    best, records = None, []
    for overrides in grid:
        model, record, scalers, schema = fit({**base, **overrides}, device)
        records.append(record)
        if best is None or (record["best_val"]["score_loss"]
                            < best[1]["best_val"]["score_loss"]):
            best = model, record, scalers, schema

    save_checkpoint(args.output, *best, device)
    args.history.parent.mkdir(parents=True, exist_ok=True)
    args.history.write_text(json.dumps(
        {"runs": records, "best_run": records.index(best[1])}, indent=2),
        encoding="utf-8")
    print(f"best: hidden={best[1]['hyperparameters']['hidden_dim']} "
          f"lr={best[1]['hyperparameters']['lr']:g}\n"
          f"-> {args.output}\n-> {args.history}")


if __name__ == "__main__":
    main()

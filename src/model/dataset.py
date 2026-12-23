"""PyTorch Dataset and DataLoaders over the prepared sequences.

    from src.model.dataset import get_dataloaders, inverse_transform_predictions
    train_loader, val_loader, test_loader, scalers, schema = get_dataloaders()

Run extract_targets.py and prepare_nn_data.py first.
"""

import json

import joblib
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.model.prepare_nn_data import (
    MASTER, SCALERS, SCHEMA, SEQ_LEN, SPLITS, build_splits)

TENSOR_KEYS = ("home_seq", "away_seq", "context", "y_score", "y_box",
               "y_score_raw", "y_box_raw")


class NFLSequenceDataset(Dataset):
    """One split. ``meta`` holds game_id, season, week and both teams, by index."""

    def __init__(self, split: dict):
        self.tensors = {key: split[key] for key in TENSOR_KEYS}
        self.meta = split["meta"]

    def __len__(self):
        return len(self.meta["game_id"])

    def __getitem__(self, index):
        item = {key: tensor[index] for key, tensor in self.tensors.items()}
        item["game_id"] = self.meta["game_id"][index]
        return item


def load_scalers() -> dict:
    return joblib.load(SCALERS)


def get_dataloaders(batch_size: int = 64, seq_len: int = SEQ_LEN):
    """Return (train_loader, val_loader, test_loader, scalers, schema).

    A ``seq_len`` other than the saved one is built in memory; the saved files
    stay as they are.
    """
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    if schema["seq_len"] == seq_len:
        splits = torch.load(SPLITS, weights_only=True)
        scalers = load_scalers()
    else:
        splits, scalers, schema = build_splits(pd.read_parquet(MASTER), seq_len)
    loaders = [
        DataLoader(NFLSequenceDataset(splits[name]), batch_size=batch_size,
                   shuffle=name == "train")
        for name in ("train", "val", "test")]
    return (*loaders, scalers, schema)


def inverse_transform_predictions(y_score_scaled, y_box_scaled, scalers):
    """Convert scaled outputs to points and to yards, touchdowns and turnovers.

    Returns two float32 CPU tensors, detached from the graph.
    """
    return tuple(
        torch.tensor(
            scalers[name].inverse_transform(
                torch.as_tensor(scaled).detach().cpu().double().numpy()),
            dtype=torch.float32)
        for name, scaled in (("score_scaler", y_score_scaled),
                             ("box_scaler", y_box_scaled)))

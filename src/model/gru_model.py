"""Hybrid box-score GRU: one shared team encoder, a score head and a box head.

Inputs and outputs are all in the scaled space built by prepare_nn_data.py; use
``inverse_transform_predictions`` to get points, yards, touchdowns and turnovers.
"""

import torch
from torch import nn


class NFLHybridGRU(nn.Module):
    """Encode both teams' recent games, fuse with the matchup, predict 2 + 10."""

    def __init__(self, team_feature_dim: int, context_dim: int,
                 hidden_dim: int = 64, num_layers: int = 2,
                 dropout: float = 0.2, score_dim: int = 2, box_dim: int = 10):
        super().__init__()
        self.config = dict(
            team_feature_dim=team_feature_dim, context_dim=context_dim,
            hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
            score_dim=score_dim, box_dim=box_dim)
        # Home and away share these weights: ~2,000 training games is little.
        self.encoder = nn.GRU(
            team_feature_dim, hidden_dim, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0)
        self.fusion = nn.Sequential(
            nn.Linear(3 * hidden_dim + context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout))
        self.score_head = nn.Linear(hidden_dim, score_dim)
        self.box_head = nn.Linear(hidden_dim, box_dim)
        self._init_weights()

    @classmethod
    def from_schema(cls, schema: dict, **kwargs) -> "NFLHybridGRU":
        """Size the network from nn_schema.json."""
        return cls(
            schema["team_feature_dim"], schema["context_dim"],
            score_dim=len(schema["score_targets"]),
            box_dim=len(schema["box_targets"]), **kwargs)

    def _init_weights(self):
        """Xavier for input weights, orthogonal (per gate) for recurrent ones."""
        hidden = self.config["hidden_dim"]
        for name, parameter in self.encoder.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(parameter)
            elif "weight_hh" in name:
                for gate in parameter.split(hidden):
                    nn.init.orthogonal_(gate)
            else:
                nn.init.zeros_(parameter)
        for module in (self.fusion[0], self.score_head, self.box_head):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def encode(self, sequence: torch.Tensor) -> torch.Tensor:
        """(batch, seq_len, features) -> (batch, hidden_dim) after the last game."""
        return self.encoder(sequence)[1][-1]

    def forward(self, home_seq, away_seq, context):
        """Return (pred_score, pred_box)."""
        home, away = self.encode(home_seq), self.encode(away_seq)
        fused = self.fusion(torch.cat([home, away, home - away, context], dim=1))
        return self.score_head(fused), self.box_head(fused)


def load_checkpoint(path, device="cpu"):
    """Return (model in eval mode, checkpoint dict) from a train.py checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = NFLHybridGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint

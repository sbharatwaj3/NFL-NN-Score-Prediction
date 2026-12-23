"""Hybrid box-score GRU: one shared team encoder, a score head and a box head.

Inputs and outputs are all in the scaled space built by prepare_nn_data.py; use
``inverse_transform_predictions`` to get points, yards, touchdowns and turnovers.

``NFLHybridGRU`` keeps the Phase 3 network as its default and adds the Phase 3.5
options. ``BlendedPredictor`` averages several of them, optionally with a linear
model on the matchup context; it is called the same way.
"""

import torch
from torch import nn


class NFLHybridGRU(nn.Module):
    """Encode both teams' recent games, fuse with the matchup, predict 2 + 10.

    * ``pooling``: "last" uses the state after the last game, "attention" a
      learned weighting of all of them (padded games get no weight).
    * ``context_skip``: the heads also see the scaled context directly.
    * ``margin_total``: predict margin and total points, then turn them into
      home and away. ``score_scale`` is the (home, away) spread in points.
    * ``box_hidden``: the box head gets its own hidden layer of this size.
    """

    def __init__(self, team_feature_dim: int, context_dim: int,
                 hidden_dim: int = 64, num_layers: int = 2,
                 dropout: float = 0.2, score_dim: int = 2, box_dim: int = 10,
                 pooling: str = "last", context_skip: bool = False,
                 margin_total: bool = False, score_scale=(1.0, 1.0),
                 box_hidden: int = 0):
        super().__init__()
        if pooling not in ("last", "attention"):
            raise ValueError(f"unknown pooling {pooling!r}")
        self.config = dict(
            team_feature_dim=team_feature_dim, context_dim=context_dim,
            hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
            score_dim=score_dim, box_dim=box_dim, pooling=pooling,
            context_skip=context_skip, margin_total=margin_total,
            score_scale=[float(s) for s in score_scale], box_hidden=box_hidden)
        # Home and away share these weights: ~2,000 training games is little.
        self.encoder = nn.GRU(
            team_feature_dim, hidden_dim, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0)
        if pooling == "attention":
            self.attention = nn.Linear(hidden_dim, 1)
        self.fusion = nn.Sequential(
            nn.Linear(3 * hidden_dim + context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout))
        head_dim = hidden_dim + (context_dim if context_skip else 0)
        self.score_head = nn.Linear(head_dim, score_dim)
        self.box_head = nn.Linear(head_dim, box_dim) if not box_hidden else (
            nn.Sequential(nn.Linear(head_dim, box_hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(box_hidden, box_dim)))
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
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                # Attention starts even, so it begins as a plain average.
                (nn.init.zeros_ if name == "attention"
                 else nn.init.xavier_uniform_)(module.weight)
                nn.init.zeros_(module.bias)

    def encode(self, sequence: torch.Tensor) -> torch.Tensor:
        """(batch, seq_len, features) -> (batch, hidden_dim)."""
        states, last = self.encoder(sequence)
        if self.config["pooling"] == "last":
            return last[-1]
        padded = (sequence == 0).all(dim=2)
        # With no games at all, fall back to the final state.
        padded = padded & ~padded.all(dim=1, keepdim=True)
        weights = self.attention(states).squeeze(2).masked_fill(
            padded, float("-inf")).softmax(dim=1)
        return (weights.unsqueeze(2) * states).sum(dim=1)

    def forward(self, home_seq, away_seq, context):
        """Return (pred_score, pred_box)."""
        # One pass over both teams is quicker than two and gives the same result.
        home, away = self.encode(torch.cat([home_seq, away_seq])).chunk(2)
        fused = self.fusion(torch.cat([home, away, home - away, context], dim=1))
        if self.config["context_skip"]:
            fused = torch.cat([fused, context], dim=1)
        score = self.score_head(fused)
        if self.config["margin_total"]:
            margin, total = score.unbind(dim=1)
            home_scale, away_scale = self.config["score_scale"]
            # Both are in units of the points spread of a margin or a total.
            spread = (home_scale ** 2 + away_scale ** 2) ** 0.5
            score = torch.stack([(total + margin) * spread / 2 / home_scale,
                                 (total - margin) * spread / 2 / away_scale], dim=1)
        return score, self.box_head(fused)


class BlendedPredictor(nn.Module):
    """Average of ``members``, blended with a linear model on the context.

    The linear part has ``linear_weight`` of the say, from 0 (none) to 1.
    """

    def __init__(self, members, linear_weight: float = 0.0):
        super().__init__()
        self.members = nn.ModuleList(members)
        first = members[0].config
        self.config = {"members": [m.config for m in members],
                       "linear_weight": float(linear_weight)}
        if linear_weight:
            self.linear = nn.Linear(
                first["context_dim"], first["score_dim"] + first["box_dim"])
        self.score_dim = first["score_dim"]

    def forward(self, home_seq, away_seq, context):
        outputs = [torch.cat(member(home_seq, away_seq, context), dim=1)
                   for member in self.members]
        blended = torch.stack(outputs).mean(dim=0)
        weight = self.config["linear_weight"]
        if weight:
            blended = (1 - weight) * blended + weight * self.linear(context)
        return blended[:, :self.score_dim], blended[:, self.score_dim:]


def model_from_config(config: dict) -> nn.Module:
    if "members" in config:
        return BlendedPredictor([NFLHybridGRU(**c) for c in config["members"]],
                                config["linear_weight"])
    return NFLHybridGRU(**config)


def load_checkpoint(path, device="cpu"):
    """Return (model in eval mode, checkpoint dict) from a train.py checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = model_from_config(checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint

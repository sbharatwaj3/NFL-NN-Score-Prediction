"""The locked model's forward pass in NumPy, for bulk simulation.

A simulated game is one small prediction, and PyTorch spends most of that time on
overhead, once for each of the five networks. ``StackedModel`` holds the same
weights side by side and runs them together. It agrees with the PyTorch model to
about 1e-6 in scaled units; it never changes a weight.
"""

import numpy as np
from scipy.special import erf, expit

from src.model.gru_model import BlendedPredictor


class StackedModel:
    def __init__(self, model: BlendedPredictor):
        config = model.members[0].config
        self.margin_total = config["margin_total"]
        if (config["pooling"] != "last" or config["context_skip"]
                or config["box_hidden"]
                or any(m.config != config for m in model.members)):
            raise ValueError("this architecture has no stacked version")
        states = [{k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}
                  for m in model.members]

        def stack(name):
            return np.stack([state[name] for state in states])

        def weight(name):
            # (members, inputs, outputs), ready for x @ weight
            return np.ascontiguousarray(stack(f"{name}").transpose(0, 2, 1))

        self.hidden = config["hidden_dim"]
        self.layers = [
            (weight(f"encoder.weight_ih_l{n}"), stack(f"encoder.bias_ih_l{n}")[:, None, None],
             weight(f"encoder.weight_hh_l{n}"), stack(f"encoder.bias_hh_l{n}")[:, None])
            for n in range(config["num_layers"])]
        self.fusion = weight("fusion.0.weight"), stack("fusion.0.bias")[:, None]
        self.norm = stack("fusion.1.weight")[:, None], stack("fusion.1.bias")[:, None]
        self.score = weight("score_head.weight"), stack("score_head.bias")[:, None]
        self.box = weight("box_head.weight"), stack("box_head.bias")[:, None]
        self.scale = np.array(config["score_scale"], np.float32)
        self.linear_weight = model.config["linear_weight"]
        if self.linear_weight:
            self.linear = (model.linear.weight.detach().numpy().T,
                           model.linear.bias.detach().numpy())

    def _encode(self, sequences) -> np.ndarray:
        """(teams, steps, features) -> (members, teams, hidden)."""
        members, h = len(self.fusion[0]), self.hidden
        teams, steps, _ = sequences.shape
        inputs = np.broadcast_to(sequences, (members, *sequences.shape))
        for from_input, input_bias, from_state, state_bias in self.layers:
            fed = (inputs.reshape(members, teams * steps, -1) @ from_input).reshape(
                members, teams, steps, -1) + input_bias
            state = np.zeros((members, teams, h), np.float32)
            outputs = np.empty((members, teams, steps, h), np.float32)
            for step in range(steps):
                own = state @ from_state + state_bias
                now = fed[:, :, step]
                gates = expit(now[..., :2 * h] + own[..., :2 * h])
                reset, update = gates[..., :h], gates[..., h:]
                new = np.tanh(now[..., 2 * h:] + reset * own[..., 2 * h:])
                state = (1 - update) * new + update * state
                outputs[:, :, step] = state
            inputs = outputs
        return state

    def __call__(self, home_seq, away_seq, context) -> np.ndarray:
        """One game's 12 scaled outputs. Inputs are (steps, features) x 2 and (context,)."""
        context = np.asarray(context, np.float32)
        encoded = self._encode(np.stack([home_seq, away_seq]).astype(np.float32))
        home, away = encoded[:, 0], encoded[:, 1]
        joined = np.concatenate(
            [home, away, home - away,
             np.broadcast_to(context, (len(home), len(context)))], axis=1)[:, None]
        fused = joined @ self.fusion[0] + self.fusion[1]
        centred = fused - fused.mean(axis=-1, keepdims=True)
        spread = np.sqrt((centred ** 2).mean(axis=-1, keepdims=True) + 1e-5)
        fused = centred / spread * self.norm[0] + self.norm[1]
        fused = fused * 0.5 * (1 + erf(fused / np.sqrt(np.float32(2))))
        score = (fused @ self.score[0] + self.score[1])[:, 0]
        if self.margin_total:
            half = np.sqrt((self.scale ** 2).sum()) / 2
            margin, total = score[:, 0], score[:, 1]
            score = np.stack([total + margin, total - margin], axis=1) * half / self.scale
        box = (fused @ self.box[0] + self.box[1])[:, 0]
        out = np.concatenate([score, box], axis=1).mean(axis=0)
        if self.linear_weight:
            flat = context @ self.linear[0] + self.linear[1]
            out = (1 - self.linear_weight) * out + self.linear_weight * flat
        return out

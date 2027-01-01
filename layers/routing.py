"""A mixer over learned slots, which makes a model blind to the order of its tokens."""

import torch
import torch.nn as nn


class Routed(nn.Module):
    """Runs a mixer over K learned slots instead of the N tokens themselves, [B, N, D] -> [B, N, D].

        r = sigmoid(W_r LayerNorm(x))                  [B, N, K], a gate for each token and slot
        s = mixer(r^T x / sum over tokens of r)        [B, K, D], weighted means of the tokens
        y = sigmoid(W_g x) * (r / sum over slots of r) s

    Tokens meet only in the sums over N, so any relabeling of the tokens relabels the output in the
    same way, whatever the mixer does with the order of its slots. The slots are learned and their
    order is fixed. There is no attention between tokens and slots: the gates of a token are read
    from that token alone. The number of parameters does not depend on N.
    """

    def __init__(self, mixer, d_model, slots):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.route = nn.Linear(d_model, slots)
        self.mixer = mixer
        self.gate = nn.Linear(d_model, d_model)

    def forward(self, x):
        r = torch.sigmoid(self.route(self.norm(x)))
        s = r.transpose(1, 2) @ x / r.sum(1).unsqueeze(-1).clamp_min(1e-6)
        y = (r / r.sum(-1, keepdim=True).clamp_min(1e-6)) @ self.mixer(s)
        return torch.sigmoid(self.gate(x)) * y

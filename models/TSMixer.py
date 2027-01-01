"""TSMixer (Chen et al., TMLR 2023)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.backbone import TokenBatchNorm, instance_statistics


def dense(d_in, d_out):
    """Linear layer that starts like the Dense layer of Keras."""
    linear = nn.Linear(d_in, d_out)
    nn.init.xavier_uniform_(linear.weight)
    nn.init.zeros_(linear.bias)
    return linear


class WindowBatchNorm(nn.Module):
    """BatchNorm over the windows, separate for every step and variable, [B, L, C] -> [B, L, C].

    The last batch of an epoch can be a single window, which has no variance. It uses the running
    statistics.
    """

    def __init__(self, seq_len, num_variables, eps):
        super().__init__()
        # The momentum, like the eps of the config, is the default of Keras.
        self.norm = nn.BatchNorm1d(seq_len * num_variables, eps=eps, momentum=0.01)

    def forward(self, x):
        flat, norm = x.flatten(1), self.norm
        if self.training and len(x) == 1:
            return F.batch_norm(
                flat, norm.running_mean, norm.running_var, norm.weight, norm.bias, eps=norm.eps
            ).view_as(x)
        return norm(flat).view_as(x)


class StepBatchNorm(TokenBatchNorm):
    """The BatchNorm of PatchTST over variables instead of patches, [B, L, C] -> [B, L, C].

    The channels are the L steps: each is normalized over all variables and windows, so a variable
    that does not move in training has no variance of its own.
    """

    def forward(self, x):
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


# `block_norm` -> norm over a window [L, C].
WINDOW_NORMS = {
    'layer': lambda L, C, eps: nn.LayerNorm((L, C), eps=eps),  # norm_type 'L' of the published code
    'batch': WindowBatchNorm,  # norm_type 'B', its default
    'patchtst': lambda L, C, eps: StepBatchNorm(L),  # a control, to which norm_eps does not apply
}


class TSMixerBlock(nn.Module):
    """Pre-norm residual block, [B, L, C] -> [B, L, C].

    A linear layer over time, then an MLP over the variables.
    """

    def __init__(self, seq_len, num_variables, d_ff, dropout, norm, eps):
        super().__init__()
        self.norm1 = WINDOW_NORMS[norm](seq_len, num_variables, eps)
        self.time_mixer = nn.Sequential(dense(seq_len, seq_len), nn.ReLU(), nn.Dropout(dropout))
        self.norm2 = WINDOW_NORMS[norm](seq_len, num_variables, eps)
        self.variable_mixer = nn.Sequential(
            dense(num_variables, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            dense(d_ff, num_variables),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.time_mixer(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.variable_mixer(self.norm2(x))


class Model(nn.Module):
    """TSMixer as in google-research/tsmixer, with reversible instance normalization.

    `d_ff` is the width of the MLP over the variables; `d_model` does not apply. No calendar
    features. The published model also learns a scale and a shift per variable in the instance
    normalization (`revin_affine=true`), which no other model here does.
    """

    def __init__(self, cfg):
        super().__init__()
        self.affine = cfg.revin_affine
        if self.affine:
            self.scale = nn.Parameter(torch.ones(cfg.num_variables))
            self.shift = nn.Parameter(torch.zeros(cfg.num_variables))
        self.blocks = nn.ModuleList(
            TSMixerBlock(
                cfg.seq_len, cfg.num_variables, cfg.d_ff, cfg.dropout, cfg.block_norm, cfg.norm_eps
            )
            for _ in range(cfg.layers)
        )
        self.head = dense(cfg.seq_len, cfg.pred_len)

    def forward(self, x, x_mark=None):
        mean, std = instance_statistics(x)
        h = (x - mean) / std
        if self.affine:
            h = h * self.scale + self.shift
        for block in self.blocks:
            h = block(h)
        y = self.head(h.transpose(1, 2)).transpose(1, 2)
        if self.affine:
            y = (y - self.shift) / self.scale
        return y * std + mean

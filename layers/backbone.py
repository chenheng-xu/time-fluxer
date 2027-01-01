"""The shell shared by PatchTST, iTransformer and TiF, and the parts that other models take from it.

Shapes: B windows, L input steps, H forecast steps, C variables, M series (the variables and, with
calendar features, four more), N tokens, D channels.
"""

import math

import torch
import torch.nn as nn

from layers.routing import Routed

NUM_CALENDAR = 4  # month, day, weekday, hour


class TokenBatchNorm(nn.BatchNorm1d):
    """BatchNorm of the published PatchTST, [B, N, D] -> [B, N, D].

    Each channel is normalized over all tokens of all series and windows of a forward pass, and with
    running statistics in evaluation.
    """

    def forward(self, x):
        return super().forward(x.flatten(0, 1)).view_as(x)


NORMS = {'layer': nn.LayerNorm, 'batch': TokenBatchNorm}


class MixerBlock(nn.Module):
    """Post-norm residual block, [B, N, D] -> [B, N, D]: the mixer over the tokens, then an FFN.

    The norm is LayerNorm, or in PatchTST the BatchNorm of the published model (`block_norm=batch`).
    """

    compiled, compiled_size = None, None

    def __init__(self, mixer, d_model, d_ff, dropout, norm='layer'):
        super().__init__()
        self.mixer = mixer
        self.norm1 = NORMS[norm](d_model)
        self.norm2 = NORMS[norm](d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def residuals(self, x):
        x = self.norm1(x + self.dropout(self.mixer(x)))
        return self.norm2(x + self.ffn(x))

    def compile_forward(self):
        """Fuse the block with torch.compile.

        Only the batch size of the first call, a full training batch, is compiled. The rare smaller
        batches take the plain path, which computes the same function.
        """
        self.compiled = torch.compile(self.residuals, dynamic=False)

    def forward(self, x):
        if self.compiled is not None:
            self.compiled_size = self.compiled_size or len(x)
            if len(x) == self.compiled_size:
                return self.compiled(x)
        return self.residuals(x)


def instance_statistics(x):
    """Mean and standard deviation of every variable over its window, [B, L, C] -> 2 x [B, 1, C].

    The instance norm of every model that has one. It has no parameters.
    """
    return x.mean(1, keepdim=True), torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)


class PatchEmbedding(nn.Module):
    """Linear embedding of the patches of every series, [B, M, L] -> [B, M, N, D].

    `patch_len == L` gives one token per series, which needs no position: with `position=False` this
    is the inverted embedding of iTransformer. Several patches per series get the fixed sinusoidal
    positions. `pad_end` zeros are appended to the normalized series before patching.
    """

    def __init__(self, seq_len, patch_len, stride, pad_end, d_model, dropout, position, bias=True):
        super().__init__()
        length = seq_len + pad_end
        assert (length - patch_len) % stride == 0, 'patches must cover the padded window exactly'
        self.patch_len, self.stride, self.pad_end = patch_len, stride, pad_end
        self.num_patches = (length - patch_len) // stride + 1
        self.proj = nn.Linear(patch_len, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            'position', sinusoid(self.num_patches, d_model) if position else None, persistent=False
        )

    def forward(self, x):
        if self.pad_end:
            x = nn.functional.pad(x, (0, self.pad_end))
        h = self.proj(x.unfold(-1, self.patch_len, self.stride))
        if self.position is not None:
            h = h + self.position
        return self.dropout(h)


def sinusoid(length, d_model):
    """Fixed sinusoidal positions, [length, d_model]."""
    position = torch.arange(length).float()[:, None]
    freq = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
    table = torch.zeros(length, d_model)
    table[:, 0::2] = torch.sin(position * freq)
    table[:, 1::2] = torch.cos(position * freq)
    return table


class Forecaster(nn.Module):
    """Instance norm -> [calendar series] -> patch embedding -> mixer blocks -> linear head.

    Tokens are [B, M, N, D]. `time_mixer` builds the layers that run over the N patches of each
    series, `variable_mixer` the layers that run over the M series at each patch. With both,
    `fusion` is 'serial' (time, then variables) or 'parallel' (two branches joined by a learned gate
    per channel). With `variable_slots` = K > 0 the variable mixers run over K routed slots, which
    makes the model blind to the order of the variables.

    With `every_position` the model has time layers only, the patches do not overlap, and one linear
    head reads the H steps after each patch from the token of that patch. All positions are trained
    and the forecast is the last one. There is no instance norm then: its statistics cover the
    window and would show a position the patches after it.
    """

    statistics = staticmethod(instance_statistics)

    def __init__(self, cfg, time_mixer=None, variable_mixer=None, fusion='serial'):
        super().__init__()
        self.calendar = cfg.calendar
        patch_len = cfg.patch_len or cfg.seq_len
        self.embedding = PatchEmbedding(
            cfg.seq_len,
            patch_len,
            cfg.stride or patch_len,
            cfg.pad_end,
            cfg.d_model,
            cfg.dropout,
            cfg.position,
            cfg.bias,
        )

        def stack(mixer, depth):
            return nn.ModuleList(
                MixerBlock(
                    mixer(), cfg.d_model, cfg.d_ff, cfg.dropout, getattr(cfg, 'block_norm', 'layer')
                )
                for _ in range(depth)
            )

        slots = getattr(cfg, 'variable_slots', 0)

        def routed_mixer():
            return Routed(variable_mixer(), cfg.d_model, slots)

        self.time_blocks = stack(time_mixer, cfg.time_layers)
        self.variable_blocks = stack(routed_mixer if slots else variable_mixer, cfg.variable_layers)
        assert fusion in ('serial', 'parallel'), fusion
        self.gate = nn.Parameter(torch.zeros(cfg.d_model)) if fusion == 'parallel' else None
        self.every_position = getattr(cfg, 'every_position', False)
        if self.every_position:
            assert not (cfg.variable_layers or cfg.calendar or cfg.pad_end)
            assert cfg.stride in (0, patch_len)
        tokens = 1 if self.every_position else self.embedding.num_patches
        self.head = nn.Linear(tokens * cfg.d_model, cfg.pred_len)

    def mix_time(self, h):
        """Run the time layers over the patches of each series, [B, M, N, D] -> [B, M, N, D]."""
        B, M, N, D = h.shape
        h = h.reshape(B * M, N, D)
        for block in self.time_blocks:
            h = block(h)
        return h.view(B, M, N, D)

    def mix_variables(self, h):
        """Run the variable layers over the series at each patch, [B, M, N, D] -> [B, M, N, D]."""
        B, M, N, D = h.shape
        h = h.transpose(1, 2).reshape(B * N, M, D)
        for block in self.variable_blocks:
            h = block(h)
        return h.view(B, N, M, D).transpose(1, 2)

    def forward(self, x, x_mark=None, all_positions=False):
        """Forecast [B, H, C] of the window `x` [B, L, C] with calendar features `x_mark` [B, L, 4].

        An `every_position` model returns the forecasts at all N positions, [B, N, H, C], with
        `all_positions=True`.
        """
        if self.every_position:
            y = self.head(self.mix_time(self.embedding(x.transpose(1, 2)))).permute(0, 2, 3, 1)
            return y if all_positions else y[:, -1]
        C = x.shape[-1]
        mean, std = self.statistics(x)
        x = (x - mean) / std
        if self.calendar:
            x = torch.cat([x, x_mark], dim=-1)

        h = self.embedding(x.transpose(1, 2))
        if self.gate is not None:
            g = torch.sigmoid(self.gate)
            h = g * self.mix_time(h) + (1 - g) * self.mix_variables(h)
        else:
            if len(self.time_blocks):
                h = self.mix_time(h)
            if len(self.variable_blocks):
                h = self.mix_variables(h)
        y = self.head(h[:, :C].flatten(2)).transpose(1, 2)
        return y * std + mean

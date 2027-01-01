"""U-Cast (Ni et al., 2025)."""

import torch
import torch.nn as nn

from layers.attention import CrossAttention
from layers.backbone import PatchEmbedding, instance_statistics


class ReduceBlock(nn.Module):
    """Learned queries that read the tokens of the level below, [B, N, D] -> [B, latents, D]."""

    def __init__(self, latents, d_model, n_heads, dropout, mixer_dropout):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(latents, d_model))
        self.mixer = CrossAttention(d_model, n_heads, mixer_dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.norm(self.dropout(self.mixer(self.queries.expand(len(x), -1, -1), x)))


class RestoreBlock(nn.Module):
    """The tokens of a finer level read the coarser one, [B, N, D], [B, latents, D] -> [B, N, D].

    A post-norm residual, as in `MixerBlock`.
    """

    def __init__(self, d_model, n_heads, dropout, mixer_dropout):
        super().__init__()
        self.mixer = CrossAttention(d_model, n_heads, mixer_dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, finer, coarser):
        return self.norm(finer + self.dropout(self.mixer(finer, coarser)))


def redundancy(level, eps=1e-3):
    """-log det of the correlation of the tokens of a level over windows and channels, per token.

    It is 0 if the tokens are uncorrelated. Computed in double precision, as nearly parallel tokens
    leave little but `eps` on the diagonal.
    """
    tokens = level.size(1)
    samples = level.transpose(1, 2).reshape(-1, tokens).double()
    samples = (samples - samples.mean(0)) / (samples.std(0) + eps)
    correlation = samples.T @ samples / (len(samples) - 1) + eps * torch.eye(
        tokens, device=level.device, dtype=samples.dtype
    )
    sign, logdet = torch.linalg.slogdet(correlation)
    return torch.where(sign > 0, -logdet / tokens, torch.zeros_like(logdet)).to(level.dtype)


class Model(nn.Module):
    """U-Cast as in UnifiedTSAI/Time-HD-Lib: one token per variable.

    `layers` attentions with learned queries divide the number of tokens by `reduction` each, and as
    many attentions go back up. As published: the linear embedding with a bias, no calendar, the two
    stacks, one head, no FFN, the sum of the embedding and the output before the head, and the
    regularizer, which training adds to the MSE (`extra_loss`, weight `alpha`). As in the other
    models here: the fused attention kernel, and dropout after the embedding and after every mixer
    instead of on the attention weights.
    """

    def __init__(self, cfg):
        super().__init__()
        self.calendar, self.alpha, self.extra_loss = cfg.calendar, cfg.alpha, None
        self.embedding = PatchEmbedding(
            cfg.seq_len,
            patch_len=cfg.seq_len,
            stride=cfg.seq_len,
            pad_end=0,
            d_model=cfg.d_model,
            dropout=cfg.dropout,
            position=False,
            bias=cfg.bias,
        )
        sizes = [max(1, cfg.num_variables // cfg.reduction)]
        while len(sizes) < cfg.layers:
            sizes.append(max(1, sizes[-1] // cfg.reduction))
        options = cfg.d_model, cfg.n_heads, cfg.dropout, cfg.mixer_dropout
        self.reduce_blocks = nn.ModuleList(ReduceBlock(size, *options) for size in sizes)
        self.bottom = nn.Linear(cfg.d_model, cfg.d_model)
        self.restore_blocks = nn.ModuleList(RestoreBlock(*options) for _ in sizes)
        self.head = nn.Linear(cfg.d_model, cfg.pred_len)

    def forward(self, x, x_mark=None):
        C = x.shape[-1]
        mean, std = instance_statistics(x)
        x = (x - mean) / std
        if self.calendar:
            x = torch.cat([x, x_mark], dim=-1)
        levels = [self.embedding(x.transpose(1, 2)).squeeze(2)]
        for block in self.reduce_blocks:
            levels.append(block(levels[-1]))
        self.extra_loss = (
            self.alpha * torch.stack([redundancy(level) for level in levels[1:]]).mean()
            if self.training
            else None
        )
        h = self.bottom(levels[-1])
        for block, finer in zip(self.restore_blocks, levels[-2::-1]):
            h = block(finer, h)
        return self.head((h + levels[0])[:, :C]).transpose(1, 2) * std + mean

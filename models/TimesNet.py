"""TimesNet (Wu et al., ICLR 2023)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.backbone import NUM_CALENDAR, instance_statistics, sinusoid


def dominant_periods(x, k):
    """The k strongest periods of the batch and their amplitude per sample.

    The periods are chosen from the spectrum averaged over the batch, so a forecast depends on the
    samples that share its batch.
    """
    amplitude = torch.fft.rfft(x, dim=1).abs()
    spectrum = amplitude.mean(0).mean(-1)
    spectrum[0] = 0
    top = torch.topk(spectrum, k).indices
    return [x.shape[1] // f for f in top.tolist()], amplitude.mean(-1)[:, top]


class ConvEmbedding(nn.Module):
    """One token per time step, [B, M, L] -> [B, L, D].

    A circular convolution of width 3 over all series, plus the fixed sinusoidal positions.
    """

    def __init__(self, num_series, seq_len, d_model, dropout, bias=True):
        super().__init__()
        self.proj = nn.Conv1d(
            num_series, d_model, kernel_size=3, padding=1, padding_mode='circular', bias=bias
        )
        nn.init.kaiming_normal_(self.proj.weight, mode='fan_in', nonlinearity='leaky_relu')
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('position', sinusoid(seq_len, d_model), persistent=False)

    def forward(self, x):
        return self.dropout(self.proj(x).transpose(1, 2) + self.position)


class Inception(nn.Module):
    """Mean of `num_kernels` 2D convolutions of widths 1, 3, 5, ..."""

    def __init__(self, d_in, d_out, num_kernels):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(d_in, d_out, kernel_size=2 * i + 1, padding=i) for i in range(num_kernels)
        )
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
            nn.init.zeros_(conv.bias)

    def forward(self, x):
        return torch.stack([conv(x) for conv in self.convs], dim=-1).mean(-1)


class TimesBlock(nn.Module):
    """Residual block, [B, T, D] -> [B, T, D].

    Folds the sequence by each dominant period, convolves in 2D, and averages by amplitude.
    """

    def __init__(self, d_model, d_ff, top_k, num_kernels):
        super().__init__()
        self.top_k = top_k
        self.mixer = nn.Sequential(
            Inception(d_model, d_ff, num_kernels), nn.GELU(), Inception(d_ff, d_model, num_kernels)
        )

    def forward(self, x):
        B, T, D = x.shape
        periods, amplitude = dominant_periods(x, self.top_k)
        outputs = []
        for period in periods:
            folded = F.pad(x, (0, 0, 0, -T % period)).view(B, -1, period, D).permute(0, 3, 1, 2)
            outputs.append(self.mixer(folded).permute(0, 2, 3, 1).reshape(B, -1, D)[:, :T])
        weight = torch.softmax(amplitude, dim=1)[:, None, None, :]
        return x + (torch.stack(outputs, dim=-1) * weight).sum(-1)


class Model(nn.Module):
    """TimesNet as in thuml/Time-Series-Library.

    Variables are mixed only by the C -> D embedding and the D -> C head. The calendar features join
    the normalized variables as four more channels of the embedding, the input that iTransformer and
    TiF-V read as four more tokens. The published model adds a separate embedding of such features
    instead, and its embedding convolution has no bias.
    """

    def __init__(self, cfg):
        super().__init__()
        self.calendar, self.pred_len = cfg.calendar, cfg.pred_len
        self.embedding = ConvEmbedding(
            cfg.num_variables + NUM_CALENDAR * cfg.calendar,
            cfg.seq_len,
            cfg.d_model,
            cfg.dropout,
            cfg.bias,
        )
        self.extend = nn.Linear(cfg.seq_len, cfg.seq_len + cfg.pred_len)
        self.blocks = nn.ModuleList(
            TimesBlock(cfg.d_model, cfg.d_ff, cfg.top_k, cfg.num_kernels) for _ in range(cfg.layers)
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.num_variables)

    def forward(self, x, x_mark=None):
        mean, std = instance_statistics(x)
        x = (x - mean) / std
        if self.calendar:
            x = torch.cat([x, x_mark], dim=-1)
        h = self.extend(self.embedding(x.transpose(1, 2)).transpose(1, 2)).transpose(1, 2)
        for block in self.blocks:
            h = self.norm(block(h))
        return self.head(h[:, -self.pred_len :]) * std + mean

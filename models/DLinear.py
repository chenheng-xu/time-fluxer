"""DLinear (Zeng et al., AAAI 2023)."""

import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """DLinear as in thuml/Time-Series-Library and the Time-HD benchmark.

    The window is split into a moving average and the rest, and each part has one linear map from L
    to H steps that all variables share, with every weight starting at 1 / L. No normalization, no
    calendar features, and no mixing of variables. The widths and the dropout of the shared
    configuration do not apply.
    """

    def __init__(self, cfg):
        super().__init__()
        self.moving_avg = cfg.moving_avg
        self.trend_head = nn.Linear(cfg.seq_len, cfg.pred_len)
        self.seasonal_head = nn.Linear(cfg.seq_len, cfg.pred_len)
        for head in (self.trend_head, self.seasonal_head):
            nn.init.constant_(head.weight, 1 / cfg.seq_len)

    def forward(self, x, x_mark=None):
        x = x.transpose(1, 2)  # [B, C, L]
        side = (self.moving_avg - 1) // 2
        trend = F.avg_pool1d(F.pad(x, (side, side), mode='replicate'), self.moving_avg, stride=1)
        return (self.trend_head(trend) + self.seasonal_head(x - trend)).transpose(1, 2)

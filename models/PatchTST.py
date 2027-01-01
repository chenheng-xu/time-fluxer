"""PatchTST (Nie et al., ICLR 2023)."""

from layers.attention import SelfAttention
from layers.backbone import Forecaster


class Model(Forecaster):
    """Self-attention over the patches of each variable; the variables stay independent."""

    def __init__(self, cfg):
        super().__init__(
            cfg,
            time_mixer=lambda: SelfAttention(
                cfg.d_model, cfg.n_heads, cfg.causal, cfg.mixer_dropout
            ),
        )

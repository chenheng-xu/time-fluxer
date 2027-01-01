"""iTransformer (Liu et al., ICLR 2024)."""

from layers.attention import SelfAttention
from layers.backbone import Forecaster


class Model(Forecaster):
    """One token per variable and self-attention over the variables."""

    def __init__(self, cfg):
        super().__init__(
            cfg,
            variable_mixer=lambda: SelfAttention(
                cfg.d_model, cfg.n_heads, dropout=cfg.mixer_dropout
            ),
        )

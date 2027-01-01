"""Time Fluxer (TiF): the variants TiF-T, TiF-V, TiF-S and TiF-P."""

from layers.backbone import NUM_CALENDAR, Forecaster
from layers.fluxer import Fluxer


class Model(Forecaster):
    """Causal fluxer layers over time and circular fluxer layers over variables.

    The config selects the variant: TiF-T has time layers only, TiF-V has variable layers only,
    TiF-S applies both in series and TiF-P in parallel. In ablations, `time_closure` and
    `variable_closure` replace the closure of an axis while the convolution keeps its scale, and
    `variable_slots` = K lets the variable layers mix K routed slots instead of the variables.
    """

    def __init__(self, cfg):
        num_tokens = (
            getattr(cfg, 'variable_slots', 0) or cfg.num_variables + NUM_CALENDAR * cfg.calendar
        )
        super().__init__(
            cfg,
            time_mixer=lambda: Fluxer(
                cfg.d_model,
                closure=cfg.time_closure,
                static=cfg.time_static_kernel,
                num_tokens=self.embedding.num_patches,
                skip=cfg.time_skip,
                dropout=cfg.mixer_dropout,
                bias=cfg.bias,
                scale=0.5**0.5 if cfg.time_closure == 'circular' else 1.0,
            ),
            variable_mixer=lambda: Fluxer(
                cfg.d_model,
                closure=cfg.variable_closure,
                dynamic=cfg.dynamic_kernel,
                static=cfg.static_kernel,
                num_tokens=num_tokens,
                kernel_rank=cfg.kernel_rank,
                kernel_hidden=cfg.kernel_hidden,
                kernel_bands=cfg.kernel_bands,
                skip=cfg.variable_skip,
                dropout=cfg.mixer_dropout,
                bias=cfg.bias,
                scale=1.0 if cfg.variable_closure == 'circular' else 2**0.5,
            ),
            fusion=getattr(cfg, 'fusion', 'serial'),
        )

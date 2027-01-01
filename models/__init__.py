"""Every model is `Model(cfg)` with `forward(x, x_mark) -> y`.

`x` [B, L, C] is the input window, `x_mark` [B, L, 4] holds its calendar features, and `y` [B, H, C]
is the forecast. The parts have the same names in every model:

    embedding              series -> tokens: `proj`, `position`, `dropout`
    blocks, <what>_blocks  the layers, in order
    mixer, <axis>_mixer    the part of a block that mixes tokens; the attention and the fluxer have
                           `proj_in` (or `proj_query`, `proj_key`, `proj_value`) and `proj_out`
    norm, norm1, norm2     normalizations of a block; `ffn` and `dropout` as in `MixerBlock`
    head, <what>_head      tokens -> H steps (TimesNet: -> C variables)

So have the options: `layers` or `<axis>_layers`, `calendar`, `bias`, `block_norm`, `dropout` and
`mixer_dropout`.
"""

from importlib import import_module

# Name of the model -> module in this folder.
MODELS = {
    'PatchTST': 'PatchTST',
    'iTransformer': 'iTransformer',
    'TiF-T': 'TiF',
    'TiF-V': 'TiF',
    'TiF-S': 'TiF',
    'TiF-P': 'TiF',
    'DLinear': 'DLinear',
    'TSMixer': 'TSMixer',
    'TimesNet': 'TimesNet',
    'U-Cast': 'UCast',
}

# (earlier, current) parts of the parameter names of DLinear, TSMixer, TimesNet and U-Cast. The
# tensors, their order and what the models compute are the same.
RENAMED = (
    ('trend.', 'trend_head.'),
    ('seasonal.', 'seasonal_head.'),
    ('.time_norm.', '.norm1.'),
    ('.time.', '.time_mixer.'),
    ('.variable_norm.', '.norm2.'),
    ('.variables.', '.variable_mixer.'),
    ('embedding.weight', 'embedding.proj.weight'),
    ('embedding.bias', 'embedding.proj.bias'),
    ('.conv.', '.mixer.'),
    ('.kernels.', '.convs.'),
    ('reduce.', 'reduce_blocks.'),
    ('restore.', 'restore_blocks.'),
)


def build_model(cfg):
    """The model that `cfg.model` names, with fresh weights."""
    return import_module(f'models.{MODELS[cfg.model]}').Model(cfg)


def load_weights(model, state):
    """`model.load_state_dict(state)` that also reads the earlier parameter names."""

    def current(key):
        for old, new in RENAMED:
            key = key.replace(old, new)
        return key

    model.load_state_dict({current(key): value for key, value in state.items()})

[← Time Fluxer](../README.md)

# Models

Every model is `Model(cfg)` with `forward(x, x_mark) -> y`, where `x` is `[B, L, C]`, `x_mark` is
`[B, L, 4]` (month, day, weekday, hour) and `y` is `[B, H, C]`. Every linear layer and convolution
has a bias.

PatchTST, iTransformer and all TiF variants are one shell, `layers/backbone.py:Forecaster`: instance
norm, linear patch embedding, post-norm mixer blocks, linear head. The norm is LayerNorm, in
PatchTST the BatchNorm of the published model. Otherwise only the mixer changes, and every mixer
maps `[B, N, D]` to `[B, N, D]`. Dropout is 0.1 after the embedding, after every mixer and in the
FFN. Inside the mixer, on the attention weights or the output of the convolution, there is none
(`mixer_dropout`).

| Model | Tokens at L = 96 | Mixer over time | Mixer over variables | Parameters at H = 96 |
|---|---|---|---|---|
| PatchTST | 12 patches per variable | `SelfAttention` | | 5.333 M |
| TiF-T | 12 patches per variable | `Fluxer(causal)` | | 5.336 M |
| iTransformer | 1 per variable + 4 calendar | | `SelfAttention` | 4.833 M |
| TiF-V | 1 per variable + 4 calendar | | `Fluxer(circular)` | 4.836 M + static kernel |
| TiF-S, TiF-P | 4 patches per variable + 4 per calendar series | `Fluxer(causal)` | `Fluxer(circular)` | 6.526 M + static kernel |

TiF-S and TiF-P have 2 of the time layers of TiF-T and 2 of the variable layers of TiF-V, with its
calendar series, on patches of 24 steps without overlap or padding (TiF-T: 16 steps, stride 8, 8
zeros at the end). The variable layers run at each of the 4 patches with shared weights and one
static kernel per layer. TiF-S applies the time layers first. TiF-P runs both stacks on the patch
embedding and adds them as `g * time + (1 - g) * variables`, where `g` is one sigmoid gate per
channel, 0.5 at the start.

The other baselines keep their own architectures behind the same interface. These are their settings
in the main table, the same on all datasets and horizons:

| Model | Options in the queue | Layers | Calendar | Parameters | Differs from the published model in |
|---|---|---|---|---|---|
| DLinear | | | no | 0.002-0.019 M | |
| TSMixer | `block_norm=layer d_ff=64 revin_affine=false` | 2 | no | 1.2-7.7 M | LayerNorm, the other choice of its code, for its default BatchNorm; no learned scale and shift in the instance norm |
| TimesNet | `bias=true calendar=true d_model=64 d_ff=64` | 2 | four more input channels | 5.0-6.6 M | how it reads the calendar; bias in the embedding convolution |
| U-Cast | | 2 down, 2 up | no | 4.6-4.8 M | dropout after the embedding and after the attention, not on its weights |

U-Cast (`models/UCast.py`), one token per variable, width 512, one head, no FFN:

```text
instance norm -> linear embedding -> C tokens
  -> C/16 -> C/256 tokens    attention of learned queries, LayerNorm
  -> linear
  -> C/16 -> C tokens        attention over the coarser level, residual, LayerNorm
  -> + embedding -> linear head
```

Training adds its regularizer to the MSE with weight 0.01: the -log det of the correlation between
the tokens of a level.

## Names of the parts

| Name | What it is | Where |
|---|---|---|
| `embedding` | series -> tokens, with `proj`, `position`, `dropout` | all but DLinear and TSMixer, which work on the series |
| `blocks`, `<what>_blocks` | the layers in order | `time_blocks`, `variable_blocks` (shell); `blocks` (TSMixer, TimesNet); `reduce_blocks`, `restore_blocks` (U-Cast) |
| `mixer`, `<axis>_mixer` | the part of a block that mixes tokens | every block; TSMixer has a `time_mixer` and a `variable_mixer` |
| `norm`, `norm1`, `norm2` | normalizations in the order of use | every block; in TimesNet one `norm` that all blocks share |
| `proj_in`, `proj_out` | projections of a mixer | attention, fluxer; the attention of U-Cast has `proj_query`, `proj_key`, `proj_value` for `proj_in` |
| `head`, `<what>_head` | the last linear map | every model; DLinear has a `trend_head` and a `seasonal_head` |
| `instance_statistics` | instance norm of a window, without parameters | every model but DLinear |
| options | `layers` or `<axis>_layers`, `calendar`, `bias`, `block_norm`, `dropout`, `mixer_dropout` | `configs/` |

## Aligned, not published, versions

iTransformer differs from TiF-V in the mixer alone. PatchTST differs from TiF-T in the mixer and the
norm; `block_norm=layer` is the control that differs in the mixer alone. The differences from the
published models are:

- PatchTST has no residual attention scores, zeros as end padding, and fixed sinusoidal positions.
  With `--accum_steps` its BatchNorm statistics come from one forward pass, not from the whole
  batch.
- iTransformer has no LayerNorm before the head. Its embedding is the published one, a linear layer
  and dropout, which TiF-V shares.

Results should be reported as aligned versions.

## Static kernel

The kernel over the variables is a dynamic part read from the input plus a static part:

| `static_kernel` | Definition | Parameters (3 layers) |
|---|---|---|
| `lowrank` (default) | `U V`: `kernel_rank` (16) coefficients per offset times as many shared channel patterns | 3 (C + 516) 16, i.e. 0.384 M at C = 7490 |
| `explicit` | one free vector per offset | 3 (C + 4) 512, i.e. 11.5 M at C = 7490 |
| `implicit` | sine MLP on Fourier features of the cyclic offset `r / N` | 0.114 M for any C |
| `none` | dynamic part only | 0 |

`dynamic_kernel=false` removes the dynamic part. These options are off by default:

- `time_static_kernel=explicit` gives the time axis a static kernel too: one vector per lag, 3 x 12
  x 512 = 0.018 M parameters in TiF-T for any C. It is added to the dynamic kernel before the causal
  convolution, so a token still reads itself and earlier tokens only.
- `time_skip` and `variable_skip` add a learned constant per channel to the kernel spectrum of their
  axis, `H = FFT(k) + s`, which equals a learned residual `s * q` inside the filter: 512 parameters
  per layer. A token only adds its own content, so the time axis stays causal.

## Order of the variables

The circular fluxer reads the order in which the variables are stored. `variable_slots=64` (off by
default; TiF-V, TiF-S, TiF-P and iTransformer) puts the mixer of every variable layer inside
`layers/routing.py`: each token gives itself to 64 learned slots through sigmoid gates that are read
from it alone, the mixer runs over the slots, and the token reads them back with the same gates. Any
relabeling of the variables then only relabels the forecast. There is no attention between variables
and slots, and the size does not depend on C. `python -m experiments.probe orders ...` tests a
trained model under other orders.

# Time Fluxer (TiF)

High-dimensional time series forecasting with one gated spectral operator on both axes: causal over
time, circular over variables. The baselines share the training loop, the data pipeline and, where
they have one, the attention layer.

| Folder | Content |
|---|---|
| `models/`, `layers/` | the ten models and the layers they share |
| `configs/` | one file per model and `train.yaml` with the protocol of all of them |
| `dataset/` | the Time-HD data |
| `experiments/` | training loop, queue, Slurm job, and the measurements on trained models |
| `scripts/` | lists of runs, jobs on the cluster, and the tables of the paper |
| `sources/` | one folder per figure of the paper |
| `manifests/` | the current lists of runs |
| `tests/` | unit tests |

## Models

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

### Names of the parts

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

### Aligned, not published, versions

iTransformer differs from TiF-V in the mixer alone. PatchTST differs from TiF-T in the mixer and the
norm; `block_norm=layer` is the control that differs in the mixer alone. The differences from the
published models are:

- PatchTST has no residual attention scores, zeros as end padding, and fixed sinusoidal positions.
  With `--accum_steps` its BatchNorm statistics come from one forward pass, not from the whole
  batch.
- iTransformer has no LayerNorm before the head. Its embedding is the published one, a linear layer
  and dropout, which TiF-V shares.

Results should be reported as aligned versions.

### Static kernel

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

### Order of the variables

The circular fluxer reads the order in which the variables are stored. `variable_slots=64` (off by
default; TiF-V, TiF-S, TiF-P and iTransformer) puts the mixer of every variable layer inside
`layers/routing.py`: each token gives itself to 64 learned slots through sigmoid gates that are read
from it alone, the mixer runs over the slots, and the token reads them back with the same gates. Any
relabeling of the variables then only relabels the forecast. There is no attention between variables
and slots, and the size does not depend on C. `python -m experiments.probe orders ...` tests a
trained model under other orders.

## Training

`configs/train.yaml` holds the protocol of every model, and `configs/<model>.yaml` may only add keys
of the architecture:

- Adam without weight decay, cosine from 1e-3 to 1e-6 over 20 epochs without warmup, clipping at 5,
  stop after 5 epochs without a better validation MSE.
- The rate is 5e-4, then 1e-4, only for a cell whose first epoch is unusable. The rule and these
  cells are in `scripts/make_queue.py`.
- The batch size is global: 32 windows per step for every dataset and any number of GPUs. An
  out-of-memory error stops the run instead of shrinking the batch; `--accum_steps` splits a batch
  to fit memory and leaves the gradient unchanged. One GPU per run is enough, so several GPUs are
  best used for several runs.
- On the GPU the mixer blocks of the shared shell are fused with `torch.compile` (`compile`) and
  matrix products use TF32 (`tf32`); weights, activations and all other operations stay FP32.
  `tests/test_compile.py` compares both with plain FP32.

```bash
export TIMEHD_ROOT=/path/to/TimeHD      # the Time-HD csv files
python -m dataset.timehd Solar          # parse a csv into the cache, once per dataset
python main.py --model TiF-V --dataset Solar --pred_len 96 --seed 42
python main.py --model TiF-V --dataset Solar --pred_len 96 static_kernel=none     # any config key
torchrun --standalone --nproc_per_node=2 main.py --model TiF-V --dataset Solar --pred_len 96
```

A run writes `runs/<name>.json` (metrics, full config, commit, time and memory per epoch) and the
best weights. It saves its state after every epoch: the same command resumes an interrupted run and
skips a finished one. A run whose gradient becomes infinite or NaN ends there; the epoch with the
best validation MSE is tested and `diverged_in_epoch` says when it happened. Without a finished
epoch there is nothing to test and the run fails.

### Names of the runs

The name is `<model>_<dataset>_L<lookback>_H<horizon>_s<seed>` and the options given on the command
line. Some finished runs were named before a default or a name changed:

- PatchTST, iTransformer and TiF without `bias=True` have no bias in the embedding and, for TiF, in
  the two projections of the fluxer; `bias=false` gives these models.
- PatchTST without `block_norm` has LayerNorm.
- TSMixer without `block_norm` has BatchNorm, and without `revin_affine` a learned scale and shift.
- TimesNet without `calendar` has no calendar; `embedding_bias` is the earlier name of its `bias`.

`models.load_weights` also reads checkpoints with earlier names of the parts.

### Many runs

A queue file lists one run per line; `scripts/make_queue.py` writes the current one.

```bash
python scripts/make_queue.py > manifests/queue.txt
python -m experiments.queue manifests/queue.txt --out_dir runs --log_dir logs
```

- **One worker per GPU:** any number of workers take runs from the queue until none is left, and
  lines can be added while they work.
- **One Slurm account:** `scripts/train.sbatch` is a job with four GPUs, on one node or several,
  that submits its own successor and by day a second job (`experiments/job.py`). `scripts/fit.sh`
  runs from cron and fits a waiting job to the free GPUs. `scripts/preflight.sbatch` measures memory
  and speed first.
- **Several jobs or accounts:** they share one queue through a folder (`scripts/pool.py`). Each
  worker claims the next open line, and a run that was stopped goes on from its newest saved epoch
  wherever that lies. `scripts/pool_open.sh <folder> list` shows the state. `scripts/pool_watch.sh`
  submits `scripts/pool.sbatch` while GPUs are free and lines are open, and `scripts/pool_node.sh`
  is the part of that job on one node. `scripts/warm.sh` keeps the environment and the data in the
  memory of each node, because a run that cannot start within ten minutes counts as failed.
- **Changes while a pool runs:** `scripts/pool_rate.sh` gives a run another learning rate,
  `scripts/pool_drop.sh` ends a run, `scripts/pool_extra.sh` adds workers to a running job, and
  `scripts/pool_collect.sbatch` copies the finished runs to one folder and compares checksums.

## Tables and figures

- `scripts/paper_main_table.py --errors` turns the result files into the rows of the table with the
  MSE and MAE of every model, `scripts/paper_counts.py` into the counts in the text, and
  `scripts/paper_ablations.py` into the tables and counts of the ablations.
- `sources/<figure>/plot.py` draws one figure each from the `data.json` that `sources/collect.py`
  writes; `sources/style.py` holds the colors and fonts they share.
  `sources/concept/` is a drawing without data. `sources/radar/` is not in the paper; the figure of
  the cost reads its test errors.
- `experiments/probe.py` measures trained models. `experiments/timing.py` measures the training time
  per sample and `experiments/memory.py` the peak memory of whole models on random inputs, both with
  the settings of training, and `experiments/mixers.py` the mixing operations alone.
  `sources/efficiency/data.py` turns their files into the data of the figure.

## Tests

```bash
python -m unittest discover tests       # CPU, about a minute
```

The tests of the compiled blocks and of attention at full size need a GPU and are skipped without
one.

## Code style

`pyproject.toml` holds the rules, for ruff 0.6.4:

```bash
ruff format .
ruff check .
shellcheck scripts/*.sh scripts/*.sbatch
```

- Lines have at most 100 characters and strings single quotes. Imports are sorted.
- Every module, class and function has a docstring that starts with one sentence on a line of its
  own; in tests the names say what they check. Shapes are written as `[B, N, D] -> [B, N, D]`.
- Comments above the code are sentences. Comments at the end of a line are short notes in lower
  case.
- Code and comments say what is done and why. Dates, results and decisions belong in the commit
  message.
- Scripts begin with what they do and how to call them.

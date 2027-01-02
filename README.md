<div align="center">

<a href="https://chenheng-xu.github.io/time-fluxer-project/"><img src="assets/banner.webp" width="100%" alt="Time Fluxer: causal in time, circular across variables. Forecasts of one day for 5162 solar plants, drawn as beams of light on a map."></a>

<h2>Causal in Time, Circular in Space for<br>High-Dimensional Time Series Forecasting</h2>

Chenheng Xu &nbsp;·&nbsp; Dan Wu &nbsp;·&nbsp; Ying Nian Wu &nbsp;·&nbsp; Yixin Zhu

<sub>Peking University &nbsp;·&nbsp; University of California, Los Angeles</sub>

<p>
<a href="https://chenheng-xu.github.io/time-fluxer-project/"><img src="https://img.shields.io/badge/Project-Page-5cf6c8?style=for-the-badge&labelColor=0d1117" alt="Project page"></a>
<a href="https://chenheng-xu.github.io/time-fluxer-project/#video"><img src="https://img.shields.io/badge/Video-2:42-5cf6c8?style=for-the-badge&labelColor=0d1117" alt="Video, 2:42"></a>
<a href="https://arxiv.org/abs/2506.09174"><img src="https://img.shields.io/badge/arXiv-2506.09174-5cf6c8?style=for-the-badge&logo=arxiv&logoColor=white&labelColor=0d1117" alt="arXiv 2506.09174"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-5cf6c8?style=for-the-badge&labelColor=0d1117" alt="MIT license"></a>
</p>

**Time Fluxer (TiF) forecasts thousands of time series at once without attention.**<br>
One fast global convolution mixes both axes, and it reads its kernel from the data.

</div>

<table>
<tr>
<td align="center" valign="top" width="33%"><h3>22 of 28</h3>settings with a lower error when the fluxer replaces attention across variables</td>
<td align="center" valign="top" width="33%"><h3>23 of 28</h3>settings in which TiF-S beats the best of six baselines</td>
<td align="center" valign="top" width="33%"><h3>57 ×</h3>faster to train than iTransformer with fused attention at 100,000 variables</td>
</tr>
</table>

<p align="center">
<a href="#the-idea">Idea</a> &nbsp;•&nbsp;
<a href="#the-layer">Layer</a> &nbsp;•&nbsp;
<a href="#results">Results</a> &nbsp;•&nbsp;
<a href="#quick-start">Quick start</a> &nbsp;•&nbsp;
<a href="#documentation">Documentation</a> &nbsp;•&nbsp;
<a href="#citation">Citation</a>
</p>

## The idea

A global convolution computed with the FFT joins the end of an axis to its beginning. Whether that is a fault or a
feature depends on the axis, so Time Fluxer closes the two axes differently.

<table>
<tr>
<td width="50%"><img src="assets/time.webp" width="100%" alt="Along time, each position reads only itself and the past."></td>
<td width="50%"><img src="assets/variables.webp" width="100%" alt="Across variables, the axis closes into a ring without an edge."></td>
</tr>
<tr>
<td align="center"><b>Along time: causal</b><br>The wrap would show a position its own target.<br>We cut it, and every position reads only the past.</td>
<td align="center"><b>Across variables: circular</b><br>Sensors have no first and no last one.<br>We keep the wrap, and no variable has an edge.</td>
</tr>
</table>

## The layer

<img src="assets/layer.webp" width="100%" alt="The fluxer splits its input into a signal, a kernel and a gate. The kernel is convolved with the signal, and the gate shapes the output.">

The **fluxer** turns its input into a signal $u$, a kernel $c$ and a gate $z$. The kernel is as long as the axis and new for
every input, and the FFT applies it in $O(N \log N)$:

```math
u, c, z = \mathrm{SiLU}(W_{\mathrm{in}}\, x), \qquad y = W_{\mathrm{out}}\, \mathrm{LayerNorm}\big((u \circledast c) \odot z\big)
```

It maps `[B, N, D]` to `[B, N, D]`, so it fits wherever self-attention does:

```python
import torch
from layers.fluxer import Fluxer

x = torch.randn(8, 1024, 512)                     # [batch, tokens, channels]
over_time = Fluxer(512, closure='causal')         # token t reads the tokens <= t
over_variables = Fluxer(512, closure='circular')  # every token reads every other one
y = over_variables(over_time(x))                  # [8, 1024, 512]
```

Four forecasters use it:

| Model | Mixes time | Mixes variables | In place of attention in |
|:--|:-:|:-:|:--|
| **TiF-T** | causal fluxer | – | PatchTST |
| **TiF-V** | – | circular fluxer | iTransformer |
| **TiF-S** | causal fluxer, first | circular fluxer, second | – |
| **TiF-P** | causal fluxer, side by side | circular fluxer, side by side | – |

## Results

Test MSE on seven [Time-HD](https://huggingface.co/datasets/Time-HD-Anonymous/High_Dimensional_Time_Series) datasets with
1105 to 7490 variables. Each number is the mean over the horizons 12, 24, 48 and 96, after 96 steps of history.

| Model | Air&nbsp;Quality | Atec | Meter | Temp | Wind | Traffic&#8209;CA | Solar |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| DLinear | 0.432 | 0.607 | 1.002 | 0.176 | 1.032 | 0.139 | 0.234 |
| TSMixer | 0.429 | 0.213 | 0.929 | 0.182 | 1.267 | 0.059 | 0.157 |
| TimesNet | 0.437 | 0.302 | 0.967 | 0.217 | 1.143 | 0.081 | 0.175 |
| PatchTST | 0.430 | 0.234 | 0.947 | 0.168 | 0.984 | 0.055 | 0.206 |
| iTransformer | 0.429 | 0.219 | 0.932 | **0.162** | 0.977 | 0.067 | 0.156 |
| U&#8209;Cast | 0.436 | 0.499 | 1.010 | 0.180 | 1.015 | 0.133 | 0.220 |
| **TiF&#8209;T** | 0.428 | 0.234 | 0.947 | 0.165 | 0.983 | 0.061 | 0.181 |
| **TiF&#8209;V** | 0.432 | **0.178** | **0.908** | **0.162** | **0.959** | 0.048 | **0.087** |
| **TiF&#8209;S** | **0.420** | 0.188 | 0.915 | 0.164 | 0.969 | **0.046** | 0.095 |
| **TiF&#8209;P** | 0.425 | 0.191 | 0.917 | 0.163 | **0.959** | 0.054 | 0.089 |

<details>
<summary><b>Every horizon, and the cost</b></summary>
<br>
<p align="center"><img src="assets/results.png" width="92%" alt="Test MSE of every model divided by that of the best baseline, for seven datasets and four horizons."></p>
<p align="center"><sub>Test MSE divided by that of the best baseline, for the horizons 12, 24, 48 and 96 from left to right. Green is lower than
every baseline, and a dot marks the best model.</sub></p>
<br>
<p align="center"><img src="assets/efficiency.png" width="92%" alt="Training time of one mixing step, of the whole model, and error against training time."></p>
<p align="center"><sub>Training time of one mixing step (a) and of the whole model (b) in single precision, and the error against the training
time on Traffic-CA (c).</sub></p>
</details>

## Quick start

```bash
git clone https://github.com/chenheng-xu/time-fluxer.git && cd time-fluxer
pip install -r requirements.txt
```

Get a dataset from Hugging Face and parse it once:

```bash
pip install -U huggingface_hub
hf download Time-HD-Anonymous/High_Dimensional_Time_Series nrel_solar_power.csv \
    --repo-type dataset --local-dir data/TimeHD
python -m dataset.timehd Solar
```

Train and test. One GPU is enough, and the same command resumes a run that was stopped:

```bash
python main.py --model TiF-V --dataset Solar --pred_len 96
```

The metrics, the full configuration and the best weights land in `runs/`.

<details>
<summary><b>All datasets and models</b></summary>
<br>

| `--dataset` | File | Variables | Sampling |
|:--|:--|--:|:--|
| `AirQuality` | `china_air_quality.csv` | 1105 | 6 hours |
| `Atec` | `atec.csv` | 1569 | 10 min |
| `Meter` | `smart_meters_in_london.csv` | 2898 | 30 min |
| `Temp` | `global_temp.csv` | 3774 | 1 hour |
| `Wind` | `global_wind.csv` | 3696 | 1 hour |
| `Solar` | `nrel_solar_power.csv` | 5162 | 5 min |
| `Traffic-CA` | `largest_ca.csv` | 7490 | 1 hour |

`--model` is one of `TiF-T`, `TiF-V`, `TiF-S`, `TiF-P`, `PatchTST`, `iTransformer`, `TimesNet`, `TSMixer`, `DLinear` and
`U-Cast`. Set `TIMEHD_ROOT` if the data are not in `data/TimeHD`. Any key of a configuration can follow the command, for
example `static_kernel=none`.

</details>

## Documentation

- [**Models**](docs/models.md): every model and option, the static kernel, the order of the variables, differences from the
  published baselines
- [**Training**](docs/training.md): the protocol, batch sizes, resuming, many runs on many GPUs
- [**Development**](docs/development.md): tables and figures of the paper, tests, code style

```text
models/       the ten models              layers/      the fluxer, attention and the shared blocks
configs/      one file per model          dataset/     the Time-HD data
experiments/  training and measurements   scripts/     lists of runs, cluster jobs, tables
sources/      the figures of the paper    tests/       python -m unittest discover tests
```

## Citation

```bibtex
@misc{xu2025causal,
  title         = {Causal in Time, Circular in Space for High-Dimensional Time Series Forecasting},
  author        = {Xu, Chenheng and Wu, Dan and Wu, Ying Nian and Zhu, Yixin},
  year          = {2025},
  eprint        = {2506.09174},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2506.09174}
}
```

## Acknowledgments

The data come from [Time-HD](https://arxiv.org/abs/2507.15119). The baselines follow the code of
[iTransformer](https://github.com/thuml/iTransformer), [PatchTST](https://github.com/yuqinie98/PatchTST),
[TimesNet](https://github.com/thuml/Time-Series-Library),
[TSMixer](https://github.com/google-research/google-research/tree/master/tsmixer),
[DLinear](https://github.com/cure-lab/LTSF-Linear) and [U-Cast](https://github.com/UnifiedTSAI/Time-HD-Lib).

See also [**Vision Fluxer**](https://github.com/chenheng-xu/vision-fluxer), the same idea for images. The code has the
[MIT license](LICENSE).

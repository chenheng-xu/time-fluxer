"""Training cost of the models of the main table on one GPU, for the efficiency figure of the paper.

    python -m experiments.timing <out.json> [model ...] [bf16] [C=<variables> ...]

A training step as `experiments.runner` takes it, with the settings of `configs/train.yaml`: 32
windows, the blocks fused by torch.compile and TF32 matrix products, on random inputs with
L = H = 96. The batch is split into the parts of the main table, and into more where a part does not
fit. Beyond the sizes of the datasets a part has four windows. Every part costs the same, so a few
parts and a few updates are timed, and a step takes as long as its parts and one update. Memory is
the peak of the allocator during a part of four windows, the same for every model.

With `bf16` the matrix products and attention run under autocast in bfloat16 and the transforms stay
in single precision.
"""

import json
import os
import platform
import statistics
import sys
import time

import torch

from experiments.runner import compile_blocks, make_optimizer
from layers.attention import SelfAttention
from layers.fluxer import Fluxer
from main import load_config
from models import build_model

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts')
)
from make_queue import task

# Number of variables of each dataset
SIZES = {
    'AirQuality': 1105,
    'Atec': 1569,
    'Meter': 2898,
    'Temp': 3774,
    'Wind': 3850,
    'Solar': 5162,
    'Traffic-CA': 7490,
}
MODELS = [
    'DLinear',
    'TSMixer',
    'TimesNet',
    'PatchTST',
    'iTransformer',
    'U-Cast',
    'TiF-T',
    'TiF-V lowrank',
    'TiF-S',
    'TiF-P',
]


def single(convolve, self, q, k):
    """The convolution in single precision inside an autocast region."""
    with torch.autocast('cuda', enabled=False):
        return convolve(self, q.float(), k.float())


def fits(function, *arguments):
    """Result of the call, or None where the GPU has too little memory for it."""
    try:
        return function(*arguments)
    except RuntimeError as error:  # torch.compile wraps the error of the allocator in its own
        if 'out of memory' not in str(error):
            raise
    return None


def settings(name, variables):
    """Config and number of parts of this model at this size, as in the main table."""
    dataset = next((d for d, c in SIZES.items() if c == variables), None)
    line = task(name, dataset or 'Traffic-CA', 96).split()
    cfg, _ = load_config(
        name.split()[0],
        dataset or 'Traffic-CA',
        96,
        overrides=[w for w in line if '=' in w and not w.startswith('lr=')],
    )
    cfg.num_variables = variables
    if dataset is None:
        return cfg, cfg.batch_size // 4
    return cfg, int(line[line.index('--accum_steps') + 1]) if '--accum_steps' in line else 1


def clock(call, warmup, repeats):
    """Seconds of each of the `repeats` calls after the warm-up."""
    seconds = []
    for _ in range(warmup + repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    return seconds[warmup:]


def measure(cfg, parts, bf16):
    """Time, memory and parameters of a training step split into `parts` passes."""
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg.tf32
    # The limit of the main table, raised where a single window would exceed it.
    SelfAttention.MAX_WEIGHTS = max(2**32, 8 * (cfg.num_variables + 4) ** 2 + 1)
    model = build_model(cfg).cuda().train()
    if cfg.compile:
        compile_blocks(model)
    optimizer = make_optimizer(model, cfg)
    windows = cfg.batch_size // parts
    x, y = (torch.randn(windows, 96, cfg.num_variables, device='cuda') for _ in range(2))
    mark = torch.zeros(windows, 96, 4, device='cuda')

    def one_part():
        with torch.autocast('cuda', torch.bfloat16, enabled=bf16):
            loss = (model(x, mark).float() - y).pow(2).mean()
        if getattr(model, 'extra_loss', None) is not None:
            loss = loss + model.extra_loss
        (loss / parts).backward()

    def update():
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
        optimizer.step()

    # The first pass compiles the blocks and the first update allocates the state of Adam.
    one_part()
    update()
    torch.cuda.reset_peak_memory_stats()
    warmup, repeats = (3, 12) if cfg.num_variables <= 20000 else (1, 4)
    part = clock(one_part, warmup, repeats)
    step = clock(update, 3, 10)
    return {
        'batch': cfg.batch_size,
        'parts': parts,
        'ms_per_sample': 1000
        * (parts * statistics.median(part) + statistics.median(step))
        / cfg.batch_size,
        'spread': (max(part) - min(part)) / statistics.median(part),
        'update_ms': 1000 * statistics.median(step),
        'peak_gib': torch.cuda.max_memory_allocated() / 2**30,
        'parameters': sum(p.numel() for p in model.parameters()),
    }


def main(out, arguments):
    """Measure the chosen models and sizes and write the file after every size."""
    bf16 = 'bf16' in arguments
    sizes = [int(a[2:]) for a in arguments if a.startswith('C=')] or [SIZES['Traffic-CA']]
    only = [a for a in arguments if a != 'bf16' and not a.startswith('C=')]
    if bf16:
        convolve = Fluxer.convolve
        Fluxer.convolve = lambda self, q, k: single(convolve, self, q, k)
    result = {
        'gpu': torch.cuda.get_device_name(),
        'torch': torch.__version__,
        'node': platform.node(),
        'free_gib_at_start': torch.cuda.mem_get_info()[0] / 2**30,
        'runs': {},
    }
    for name in [m for m in MODELS if not only or m.split()[0] in only]:
        for variables in sizes:
            cfg, parts = settings(name, variables)
            r = None
            while r is None and parts <= cfg.batch_size:
                r = fits(measure, cfg, parts, bf16)
                parts *= 1 if r else 2
            if r and cfg.batch_size // parts > 4:
                r['peak_gib'] = measure(cfg, cfg.batch_size // 4, bf16)['peak_gib']
            result['runs'].setdefault(name.split()[0], {})[variables] = r
            print(
                f'[timing] {name} C={variables}:',
                r and {k: round(v, 3) for k, v in r.items()},
                flush=True,
            )
            with open(out, 'w') as f:
                json.dump(result, f, indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])

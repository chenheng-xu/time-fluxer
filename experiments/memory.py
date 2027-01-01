"""Peak memory of one training step at batch one against the number of variables.

    python -m experiments.memory <out.json> [model ...] [alone] [C=<variables> ...]

For the memory table of the paper. Random inputs, L = H = 96, with the settings of training (blocks
fused by torch.compile, TF32 matrix products), second step (the first one allocates the state of
Adam). `iTransformer-written` computes its attention with the scores stored. A size that does not
fit is recorded with the memory that was free, since another process may hold a part. That process
keeps 4 GiB to grow, unless `alone` says that it is stopped.
"""

import json
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.runner import compile_blocks, make_optimizer
from experiments.timing import MODELS, fits, task
from layers.attention import SelfAttention
from main import load_config
from models import build_model

KERNELS = (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH)
COUNTS = (1000, 2000, 4000, 8000, 12000, 16000, 20000, 32000, 50000, 100000)


def peak(name, variables):
    """Peak memory in GiB of a training step of the model `name` with this many variables."""
    line = task(name, 'Traffic-CA', 96).split()
    cfg, _ = load_config(
        name.split()[0],
        'Traffic-CA',
        96,
        overrides=[w for w in line if '=' in w and not w.startswith('lr=')],
    )
    cfg.num_variables = variables
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg.tf32
    model = build_model(cfg).cuda().train()
    if cfg.compile:
        compile_blocks(model)
    optimizer = make_optimizer(model, cfg)
    x, y = (torch.randn(1, 96, variables, device='cuda') for _ in range(2))
    for _ in range(2):
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        (model(x, torch.zeros(1, 96, 4, device='cuda')) - y).pow(2).mean().backward()
        optimizer.step()
    return torch.cuda.max_memory_allocated() / 2**30


def main(out, arguments):
    """Measure the chosen models and sizes and write the file after every size."""
    SelfAttention.MAX_WEIGHTS = 2**62
    free, total = torch.cuda.mem_get_info()
    free -= 0 if 'alone' in arguments else 4 * 2**30
    torch.cuda.set_per_process_memory_fraction(free / total)
    sizes = [int(a[2:]) for a in arguments if a.startswith('C=')] or COUNTS
    only = [a for a in arguments if a != 'alone' and not a.startswith('C=')]
    result = {}
    for name in [m for m in MODELS + ['iTransformer-written'] if not only or m.split()[0] in only]:
        for variables in sizes:
            torch.cuda.empty_cache()
            kernel = [SDPBackend.MATH] if name.endswith('-written') else list(KERNELS)
            with sdpa_kernel(kernel):
                gib = fits(peak, name.replace('-written', ''), variables)
            r = {'peak_gib': gib} if gib else {'peak_gib': None, 'free_gib': free / 2**30}
            result.setdefault(name.split()[0], {})[variables] = r
            print(f'[memory] {name} C={variables}: {r}', flush=True)
            with open(out, 'w') as f:
                json.dump(result, f, indent=1)
            if r['peak_gib'] is None:
                break


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])

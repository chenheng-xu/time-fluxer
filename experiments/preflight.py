"""Memory and speed of one optimizer step on random data of the real shapes.

    python -m experiments.preflight TiF-V,PatchTST Solar,Traffic-CA [key=value ...]

For each pair, finds the fewest accumulation steps that fit on this GPU and prints peak memory,
seconds per step and the resulting time per epoch.
"""

import sys
import time
from functools import partial

import numpy as np
import torch

from dataset.timehd import cache_paths
from experiments.runner import compile_blocks, make_optimizer, seed_everything
from main import load_config
from models import build_model


def train_step(model, optimizer, batch, accum, clip_norm):
    """One optimizer step on the same small batch `accum` times, as in experiments/runner.py."""
    x, mark, y = batch
    optimizer.zero_grad(set_to_none=True)
    for _ in range(accum):
        loss = (model(x, mark) - y).pow(2).mean()
        extra = getattr(model, 'extra_loss', None)
        ((loss if extra is None else loss + extra) / accum).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
    optimizer.step()


def measure(model_name, dataset, overrides, seconds=6.0):
    """Print one line for a model on a dataset, timed over at least `seconds`."""
    steps_total, channels = np.load(cache_paths(dataset)[0], mmap_mode='r').shape
    cfg, _ = load_config(model_name, dataset, 96, overrides=overrides)
    cfg.num_variables = channels
    torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
    batches = -(-(int(0.7 * steps_total) - cfg.seq_len - cfg.pred_len + 1) // cfg.batch_size)
    accum = 1
    while accum <= cfg.batch_size:
        try:
            seed_everything(cfg.seed)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = build_model(cfg).cuda()
            if cfg.compile:
                compile_blocks(model)
            optimizer = make_optimizer(model, cfg)
            size = cfg.batch_size // accum
            x = torch.randn(size, cfg.seq_len, channels, device='cuda')
            mark = torch.randint(0, 24, (size, cfg.seq_len, 4), device='cuda').float()
            y = torch.randn(size, cfg.pred_len, channels, device='cuda')
            step = partial(train_step, model, optimizer, (x, mark, y), accum, cfg.clip_norm)
            step()
            step()
            torch.cuda.synchronize()
            start, count = time.time(), 0
            while count < 3 or time.time() - start < seconds:
                step()
                torch.cuda.synchronize()
                count += 1
            per_step = (time.time() - start) / count
            params = sum(p.numel() for p in model.parameters()) / 1e6
            print(
                f'{model_name:13s} {dataset:11s} C={channels} params={params:.3f}M accum={accum} '
                f'peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB '
                f'step={per_step * 1000:.0f}ms epoch={batches}x = {per_step * batches / 60:.1f}min',
                flush=True,
            )
            return
        except RuntimeError as error:
            # torch.compile wraps the error when the memory ends while it compiles.
            full = isinstance(error, torch.cuda.OutOfMemoryError)
            if not full and 'OutOfMemoryError' not in str(error):
                raise
            model = optimizer = x = mark = y = step = None  # so that the memory is free again
            torch._dynamo.reset()
            accum *= 2
    print(f'{model_name} {dataset}: does not fit', flush=True)


if __name__ == '__main__':
    print(torch.cuda.get_device_name(), torch.__version__, 'overrides:', sys.argv[3:], flush=True)
    for dataset_name in sys.argv[2].split(','):
        for name in sys.argv[1].split(','):
            measure(name, dataset_name, sys.argv[3:])

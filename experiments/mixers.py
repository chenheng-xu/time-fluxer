"""Time of the mixing operations alone, for the efficiency figure of the paper.

    python -m experiments.mixers <out.json> <operation> [bf16]

A training step of one operation on random inputs: forward and backward at width 512, eight heads
and four sequences. The projections that attention and the fluxer both pay are not timed. TF32
matrix products are on, as in training; they act on the explicit attention only. Each operation
runs in its own process, because the scores of the explicit attention disturb the allocator. With
`bf16` attention runs in bfloat16 and the transforms stay in single precision.
"""

import json
import math
import statistics
import sys
import time

import torch
import torch.nn.functional as F

WIDTH, HEADS, BATCH = 512, 8, 4
OPERATIONS = ('attention_written', 'attention_fused', 'fluxer_causal', 'fluxer')
# Tokens on the variable axis of each dataset, the variables and four calendar tokens
DATASETS = {
    'Air Quality': 1109,
    'Atec': 1573,
    'Meter': 2902,
    'Wind': 3854,
    'Temp': 3778,
    'Solar': 5166,
    'Traffic-CA': 7494,
    'Wiki-20k': 20004,
}


def smooth(n):
    """The smallest number from n on with the prime factors 2, 3 and 5 only."""
    while True:
        rest = n
        for p in (2, 3, 5):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            return n
        n += 1


def sizes():
    """Name -> number of tokens: the datasets, their smooth neighbors, and powers of two."""
    named = dict(DATASETS)
    named.update({f'{name} (smooth)': smooth(n) for name, n in DATASETS.items()})
    named.update({f'2^{e}': 2**e for e in range(10, 18)})
    return dict(sorted(named.items(), key=lambda item: item[1]))


def make_step(operation, n, dtype):
    """A call that runs the operation on n tokens forward and backward."""
    generator = torch.Generator(device='cuda').manual_seed(42)

    def leaf(*shape):
        return torch.randn(*shape, device='cuda', dtype=dtype, generator=generator).requires_grad_()

    if operation.startswith('attention'):
        leaves = [leaf(BATCH, HEADS, n, WIDTH // HEADS) for _ in range(3)]
        q, k, v = leaves

        def mix():
            if operation == 'attention_fused':
                return F.scaled_dot_product_attention(q, k, v)
            return torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(WIDTH // HEADS), -1) @ v

    else:
        leaves = [leaf(BATCH, n, WIDTH) for _ in range(2)]
        q, k = leaves
        length = 2 * n if operation == 'fluxer_causal' else n

        def mix():
            Q, K = (torch.fft.rfft(t.float(), n=length, dim=1, norm='ortho') for t in (q, k))
            return torch.fft.irfft(Q * K, n=length, dim=1, norm='ortho')[:, :n].to(dtype)

    def step():
        for t in leaves:
            t.grad = None
        mix().float().sum().backward()

    return step


def measure(operation, n, dtype):
    """Milliseconds per step, the median of seven repeats, and their spread."""
    torch.cuda.empty_cache()
    step = make_step(operation, n, dtype)
    step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    step()
    torch.cuda.synchronize()
    # A repeat takes about a quarter of a second, or one step where that is longer
    steps = max(1, min(200, round(0.25 / (time.perf_counter() - start))))
    repeats = []
    for i in range(10 if steps > 1 else 4):
        start = time.perf_counter()
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
        if i >= (3 if steps > 1 else 1):
            repeats.append(1000 * (time.perf_counter() - start) / steps)
    middle = statistics.median(repeats)
    return {'n': n, 'ms': middle, 'spread': (max(repeats) - min(repeats)) / middle}


def main(out, operation, *flags):
    """Measure the operation at every size and write the file after each."""
    assert operation in OPERATIONS, operation
    dtype = torch.bfloat16 if 'bf16' in flags else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    result = {
        'operation': operation,
        'dtype': str(dtype),
        'gpu': torch.cuda.get_device_name(),
        'torch': torch.__version__,
        'runs': {},
    }
    for name, n in sizes().items():
        try:
            r = measure(operation, n, dtype)
        except torch.cuda.OutOfMemoryError:
            r = {'n': n, 'ms': None}
        result['runs'][name] = r
        print(f'[mixers] {operation} {name}: {r}', flush=True)
        with open(out, 'w') as f:
            json.dump(result, f, indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])

"""Measure the structure of the datasets on both axes, on the training part of each.

    python sources/datasets/structure.py <output folder> [<dataset> ...]

Writes one npz per dataset, which sources/datasets/data.py turns into the data of the figure. Reads
the cache of dataset/timehd.py in the folder TIMEHD_ROOT. The largest datasets take a few minutes
and about 10 GB of memory.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset.timehd import DATASETS, cache_paths, read_npy

LAGS = range(1, 97)
EDGES = np.linspace(-1, 1, 201)  # bins of the correlations


def standardized(name):
    """The training part [T, C] of a dataset, scaled as in training."""
    values = read_npy(cache_paths(name)[0])
    values = values[: int(len(values) * 0.7)]
    scale = values.std(0)
    scale[scale < 1e-8] = 1
    return (values - values.mean(0)) / scale


def structure(x):
    """Spectrum and histogram of the correlations between variables, and the autocorrelation."""
    steps, variables = x.shape
    correlation = (x.T @ x / steps).astype(np.float64)
    pairs = correlation[np.triu_indices(variables, 1)]
    acf = [np.einsum('tc,tc->c', x[:-lag], x[lag:]) / steps for lag in LAGS]
    return {
        'evals': np.linalg.eigvalsh(correlation)[::-1].clip(0),
        'corr_hist': np.histogram(pairs.clip(-1, 1), EDGES)[0],
        'corr_edges': EDGES,
        'acf_q': np.quantile(acf, (0.25, 0.5, 0.75), axis=1),
        'meta': json.dumps({'C': variables, 'steps': steps, 'corr': float(np.abs(pairs).mean())}),
    }


def main():
    """Measure the datasets that were asked for, or all of them."""
    folder, names = sys.argv[1], sys.argv[2:] or list(DATASETS)
    os.makedirs(folder, exist_ok=True)
    for name in names:
        out = structure(standardized(name))
        np.savez(os.path.join(folder, f'{name}.npz'), **out)
        share = np.cumsum(out['evals']) / out['evals'].sum()
        print(
            f'[structure] {name}: {np.searchsorted(share, 0.9) + 1} of {len(share)} components '
            f'hold 90% of the variance, mean absolute correlation '
            f'{json.loads(out["meta"])["corr"]:.2f}, median autocorrelation at lag {LAGS[-1]} '
            f'{out["acf_q"][1][-1]:.2f}',
            flush=True,
        )


if __name__ == '__main__':
    main()

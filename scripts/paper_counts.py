r"""Counts and rows of the paper that follow from the main table.

    cd <folder of the runs>
    grep -HoE '"(mse|mae|best_val_mse|num_params)": *[^,}]+' runs/*_s42*.json |
        python scripts/paper_counts.py

For the experiments section and the appendix. A difference of at most 1% in MSE counts as a tie.
Every cell is the run of the main table (paper_main_table.tags).
"""

import re
import statistics
import sys

from paper_main_table import COLUMNS, DATASETS, HORIZONS, tags

LINE = re.compile(r'(?:.*/)?([^/]+)\.json:\s*"(\w+)":\s*([-+.\deE]+)')
records = {}
for text in sys.stdin:
    match = LINE.match(text)
    if match:
        records.setdefault(match[1], {}).setdefault(match[2], float(match[3]))
MODELS = list(COLUMNS)
OURS = [m for m in MODELS if m.startswith('TiF')]
BASELINES = [m for m in MODELS if m not in OURS]
CELLS = [(d, h) for d, _ in DATASETS for h in HORIZONS]


def get(model, cell, key='mse'):
    """One field of the run of a cell (dataset, horizon) in the main table."""
    d, h = cell
    return records[f'{model}_{d}_L96_H{h}_s42{tags(model, d, h, None)}'][key]


def compare(title, ratio):
    """Print how often the ratios of a comparison are below one, with ties at 1%."""
    values = list(ratio.values())
    win, loss = sum(v < 0.99 for v in values), sum(v > 1.01 for v in values)
    print(
        f'{title}: lower in {sum(v < 1 for v in values)} of {len(values)}; '
        f'win/tie/loss at 1%: {win}/{len(values) - win - loss}/{loss}; '
        f'lowest {min((round(v, 3), c) for c, v in ratio.items())}'
    )
    print('   not lower:', {c: round(v, 4) for c, v in ratio.items() if v >= 1})


print('substitution (tab:swap, fig:swap)')
for ours, host in (('TiF-V', 'iTransformer'), ('TiF-T', 'PatchTST')):
    compare(f'{ours} / {host}', {c: get(ours, c) / get(host, c) for c in CELLS})
    print('   MAE lower in', sum(get(ours, c, 'mae') < get(host, c, 'mae') for c in CELLS))
    lower, mean = {}, {}
    for d, _ in DATASETS:
        a, b = ([get(m, (d, h)) for h in HORIZONS] for m in (ours, host))
        lower[d], mean[d] = sum(x < y for x, y in zip(a, b)), round(sum(a) / sum(b), 3)
    print('   per dataset:', lower)
    print('   mean over horizons:', mean)

print('against the best baseline (paragraph Results)')
best = {c: min(get(m, c) for m in BASELINES) for c in CELLS}
for m in OURS:
    compare(m, {c: get(m, c) / best[c] for c in CELLS})
lead = {c: min(get(m, c) for m in OURS) / best[c] for c in CELLS}
compare('best variant', lead)
print(
    '   lead in %:',
    {
        d: [round(100 * (1 - f(lead[d, h] for h in HORIZONS)), 1) for f in (max, min)]
        for d, _ in DATASETS
    },
)
alone = {c: min(get('DLinear', c), get('PatchTST', c)) for c in CELLS}
print(
    'lower than the better channel-independent baseline:',
    {
        m: sum(get(m, c) < alone[c] for c in CELLS)
        for m in ('iTransformer', 'TSMixer', 'TimesNet', 'U-Cast')
    },
)
print(
    'range of the MSE:',
    *(round(f(get(m, c) for m in MODELS for c in CELLS), 3) for f in (min, max)),
)
print(
    'parameters in M:',
    {
        m: [round(f(get(m, c, 'num_params') for c in CELLS) / 1e6, 3) for f in (min, max)]
        for m in MODELS
    },
)

print('serial or parallel (tab:ablation); bold is the choice of the validation error')
ratio = {c: get('TiF-S', c) / get('TiF-P', c) for c in CELLS}
serial = {c: get('TiF-S', c, 'best_val_mse') < get('TiF-P', c, 'best_val_mse') for c in CELLS}
compare('TiF-S / TiF-P', ratio)
print(
    '   validation choice leads the best baseline in',
    sum(get('TiF-S' if serial[c] else 'TiF-P', c) < best[c] for c in CELLS),
    '; median TiF-V / better wiring',
    round(
        statistics.median(get('TiF-V', c) / min(get('TiF-S', c), get('TiF-P', c)) for c in CELLS), 3
    ),
)
for c in CELLS:
    a, b = (f'{get(m, c):.3f}' for m in ('TiF-S', 'TiF-P'))
    print(
        c[0],
        f'& ${c[1]}$ &',
        f'\\textbf{{{a}}} & {b} & serial' if serial[c] else f'{a} & \\textbf{{{b}}} & parallel',
        '\\\\',
    )

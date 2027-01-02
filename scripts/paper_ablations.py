r"""Tables and counts of the ablations in the appendix of the paper.

    grep -HoE '"mse": *[^,}]+' runs/*_s42*.json | \
        python scripts/paper_ablations.py [<data.json of the context figure>]

Input: one line per run, from any number of folders; the first file of a run counts. Changes are
relative, in percent of the reference, and a change of at most 1% counts as a tie. The option
`bias=True` is dropped from the names, so both rounds of runs can be read.
"""

import json
import re
import statistics
import sys

NAMES = {
    'AirQuality': 'Air Quality',
    'Atec': 'Atec',
    'Meter': 'Meter',
    'Temp': 'Temp',
    'Wind': 'Wind',
    'Traffic-CA': 'Traffic-CA',
    'Solar': 'Solar',
}
H = (12, 24, 48, 96)
VARIABLE_AXIS, TIME_AXIS = ('Atec', 'Wind', 'Solar'), ('AirQuality', 'Atec', 'Wind')
runs = {}
for text in sys.stdin:
    m = re.match(r'(?:.*/)?([^/]+)\.json:"mse": *([0-9.eE+-]+)', text)
    if m:
        runs.setdefault(re.sub(r'_bias=True', '', m.group(1)), float(m.group(2)))


def mse(model, d, h, options, L=96):
    """Test MSE of a run with these options, or None."""
    return runs.get(f'{model}_{d}_L{L}_H{h}_s42' + (f'_{options}' if options else ''))


def summary(changes):
    """Counts, median and range of a list of changes in percent."""
    c = [v for v in changes if v is not None]
    if not c:
        return 'none'
    return (
        f'{sum(v > 0 for v in c)} of {len(c)} higher, median {statistics.median(c):+.1f}, '
        f'range {min(c):+.1f} to {max(c):+.1f}, above +1: {sum(v > 1 for v in c)}, '
        f'within 1: {sum(abs(v) <= 1 for v in c)}, below -1: {sum(v < -1 for v in c)}'
    )


def cells(values):
    """Changes in percent as cells of a LaTeX table."""
    return ' & '.join('--' if v is None else f'${v:+.1f}$' for v in values)


def change(a, b):
    """Change from `b` to `a` in percent, or None if one of them is missing."""
    return None if a is None or b is None else 100 * (a / b - 1)


V, CAL = 'TiF-V', 'static_kernel=lowrank'
NOCAL = 'calendar=False_static_kernel=lowrank_variable_closure='
ARMS = {
    'one-sided padding': (NOCAL + 'causal', NOCAL + 'circular', VARIABLE_AXIS),
    'symmetric padding': (NOCAL + 'symmetric', NOCAL + 'circular', VARIABLE_AXIS),
    'no calendar': (NOCAL + 'circular', CAL, VARIABLE_AXIS),
    'routed slots': (CAL + '_variable_slots=64', CAL, VARIABLE_AXIS),
    'no dynamic kernel': ('dynamic_kernel=False_static_kernel=lowrank', CAL, tuple(NAMES)),
}
print('== variable axis: change of the MSE of TiF-V in percent')
for arm, (options, reference, datasets) in ARMS.items():
    rows = {
        d: [change(mse(V, d, h, options), mse(V, d, h, reference)) for h in H] for d in datasets
    }
    print(f'{arm}: ' + summary([v for r in rows.values() for v in r]))
    for d, r in rows.items():
        c = [v for v in r if v is not None]
        if c:
            print(
                f'    {NAMES[d]} & {cells(r)} | median {statistics.median(c):+.1f} '
                f'higher {sum(v > 0 for v in c)} of {len(c)}'
            )

print('== time axis: circular instead of causal, flattened head, percent')
CAUSAL, CIRCULAR = 'time_static_kernel=none', 'time_closure=circular_time_static_kernel=none'
rows = {
    d: [change(mse('TiF-T', d, h, CIRCULAR), mse('TiF-T', d, h, CAUSAL)) for h in H]
    for d in TIME_AXIS
}
for d, r in rows.items():
    print(f'            {NAMES[d]} & {cells(r)} \\\\')
print(summary([v for r in rows.values() for v in r]))
wins = []
for options in (CAUSAL, CIRCULAR):
    pairs = [
        (mse('TiF-T', d, h, options), mse('PatchTST', d, h, 'block_norm=batch'))
        for d in TIME_AXIS
        for h in H
    ]
    wins.append(sum(a < b for a, b in pairs if a and b))
print('lower than PatchTST with the causal and with the circular closure:', wins, 'of 12')

print('== order of the variables, H = 96')
HOST = {'Atec': '', 'Wind': '', 'Solar': 'lr=0.0005'}
for d in VARIABLE_AXIS:
    for model, options in ((V, CAL), ('iTransformer', '')):
        first = mse(model, d, 96, options if model == V else HOST[d])
        others = [
            mse(model, d, 96, '_'.join(filter(None, (options, f'var_permute={k}'))))
            for k in (1, 2, 3)
        ]
        if first and all(others):
            four = (first, *others)
            spread = 100 * statistics.stdev(four) / statistics.mean(four)
            print(
                f'            {NAMES[d]} & {model} & '
                + ' & '.join(f'${v:.3f}$' for v in four)
                + f' & ${spread:.1f}$ \\\\',
                '| changes',
                [round(change(v, first), 1) for v in others],
            )
        elif first:
            print(f'            {NAMES[d]} & {model} & ${first:.3f}$ & -- & -- & -- & -- \\\\')

print('== fluxer over learned slots, which ignores the order')
# learning rate of iTransformer at H = 12, 24, 48, 96, where it is not the default
RATES = {'Solar': ('lr=0.0005', 'lr=0.0001', 'lr=0.0005', 'lr=0.0005')}
gaps = []
for d in VARIABLE_AXIS:
    rows = {
        V: [mse(V, d, h, CAL) for h in H],
        f'{V} with slots': [mse(V, d, h, CAL + '_variable_slots=64') for h in H],
        'iTransformer': [mse('iTransformer', d, h, r) for h, r in zip(H, RATES.get(d, [''] * 4))],
    }
    for model, r in rows.items():
        cell = ' & '.join('--' if v is None else f'{v:.3f}' for v in r)
        print(f'        {NAMES[d]} & {model} & {cell} \\\\')
    gaps += [change(a, b) for a, b in zip(rows[f'{V} with slots'], rows['iTransformer'])]
print('slots against iTransformer:', summary(gaps))

if len(sys.argv) > 1:
    print('== one model for every history')
    with open(sys.argv[1]) as f:
        data = json.load(f)
    pairs = [(d, c) for d in data for c in ('16', '32', '48', '64', '80')]

    def compare(name, a, b, where):
        """Print the ratio of the MSE of two ways to forecast at (dataset, length) pairs."""
        r = [
            (data[d][a][c] / data[d][b][c], d, c)
            for d, c in where
            if data[d][a] and data[d][b] and data[d][a].get(c) and data[d][b].get(c)
        ]
        v = [x[0] for x in r]
        if v:
            print(
                f'{name}: lower in {sum(x < 1 for x in v)} of {len(v)}, '
                f'median ratio {statistics.median(v):.2f}, '
                f'range {min(r)[0]:.2f} {min(r)[1:]} to {max(r)[0]:.2f} {max(r)[1:]}, '
                f'within 1 %: {sum(abs(x - 1) <= 0.01 for x in v)}'
            )

    full = [(d, '96') for d in data]
    for title, where in (('shorter histories', pairs), ('full window', full)):
        print(title)
        compare('  causal / one model per length', 'causal', 'separate', where)
        compare('  causal attention / causal', 'attention', 'causal', where)
        compare('  filled full-window model / causal', 'filled', 'causal', where)
        compare('  circular / causal', 'circular', 'causal', where)
    for d in data:
        print(
            ' ',
            d,
            {
                a: {c: v and round(v, 3) for c, v in (data[d][a] or {}).items()}
                for a in ('separate', 'causal')
            },
        )

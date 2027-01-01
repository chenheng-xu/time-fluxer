r"""Write sources/<figure>/data.json of the figures that show test errors or kernels.

    python sources/collect.py [--probe <folder of experiments.probe>] [--solar <csv of Solar>] \
        <folder with runs> [...]

Every cell is the run of the main table (options and learning rate as in
scripts/paper_main_table.py). A cell that is not finished is null, and the figures leave it out.
"""

import argparse
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'scripts'))
from paper_main_table import COLUMNS, DATASETS, HORIZONS, tags  # noqa: E402

# Datasets of the ablations on each axis
VARIABLE_AXIS, TIME_AXIS = ('Atec', 'Wind', 'Solar'), ('AirQuality', 'Atec', 'Wind')
# Models of the Solar figure: the map shows the first two, the curves show all
SOLAR = ('TiF-V', 'iTransformer', 'TiF-P', 'TSMixer')
# Figures whose data.json is indented, since it is small
INDENTED = ('radar', 'swap', 'horizons', 'varclosure', 'context')


def results(folders):
    """Run name -> result file; the first folder that has a run counts."""
    files = {}
    for folder in folders:
        for name in os.listdir(folder):
            if name.endswith('.json'):
                files.setdefault(name[:-5], os.path.join(folder, name))
    return files


def read(path):
    """Content of a json file, or None if there is none."""
    if path is None or not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def write(figure, data):
    """Write data.json of a figure."""
    os.makedirs(os.path.join(HERE, figure), exist_ok=True)
    with open(os.path.join(HERE, figure, 'data.json'), 'w') as f:
        json.dump(data, f, indent=1 if figure in INDENTED else None)


def history(files, probe):
    """Write the data of the figures bc, context and kernel.

    They hold the MSE of one TiF-T for every history length, that of its alternatives, and the
    kernels.
    """
    every = 'every_position=True_pad_end=0_stride=16'
    fluxer = f'TiF-T_%s_L96_H96_s42_bias=True_{every}'
    arms = {
        'causal': f'{fluxer}_time_static_kernel=none',
        'circular': f'{fluxer}_time_closure=circular_time_static_kernel=none',
        'attention': f'PatchTST_%s_L96_H96_s42_bias=True_block_norm=layer_causal=True_{every}',
    }
    errors, kernels = {}, {}
    for d in TIME_AXIS:
        row, full = {}, f'TiF-T_{d}_L96_H96_s42_bias=True_time_static_kernel=none'
        for arm, name in arms.items():
            r = read(os.path.join(probe, f'contexts_{name % d}.json'))
            row[arm] = r and {c: rules['pad'] for c, rules in r['values'].items()}
        # The best way to fill the window, case by case.
        filled = read(os.path.join(probe, f'contexts_{full}.json'))
        row['filled'] = filled and {c: min(rules.values()) for c, rules in filled['values'].items()}
        row['separate'] = {}
        for c in range(16, 97, 16):
            shorter = f'TiF-T_{d}_L{c}_H96_s42_bias=True_seq_len={c}_time_static_kernel=none'
            r = read(files.get(full if c == 96 else shorter))
            row['separate'][c] = r and r['mse']
        errors[d] = row
        taps = {
            arm: read(os.path.join(probe, f'taps_{arms[arm] % d}.json'))
            for arm in ('causal', 'circular')
        }
        kernels[d] = {
            arm: t and [layer['share'] for layer in t['values'].values()] for arm, t in taps.items()
        }
    write('context', errors)
    write('kernel', kernels)
    write('bc', {'errors': errors, 'kernels': kernels})


def main():
    """Write the data of every figure whose inputs were given."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe')
    parser.add_argument(
        '--solar', help='csv of the Solar dataset: its column names hold the coordinates'
    )
    parser.add_argument('folders', nargs='+')
    args = parser.parse_args()
    files = results(args.folders)

    def cell(model, dataset, horizon):
        return f'{model}_{dataset}_L96_H{horizon}_s42{tags(model, dataset, horizon, None)}'

    table = {}
    for dataset, _ in DATASETS:
        for horizon in HORIZONS:
            for model, options in COLUMNS.items():
                r = None if options is None else read(files.get(cell(model, dataset, horizon)))
                table.setdefault(model, {}).setdefault(dataset, {})[horizon] = r and r['mse']
    for figure in ('radar', 'swap', 'horizons'):
        write(figure, table)
    print({m: sum(v is not None for d in table[m].values() for v in d.values()) for m in table})

    if args.probe and args.solar:
        with open(args.solar) as f:
            columns = next(csv.reader(f))[1:]
        where = [re.match(r'Actual_(-?[\d.]+)_(-?[\d.]+)_', c).groups() for c in columns]
        errors = {
            m: read(os.path.join(args.probe, f'errors_{cell(m, "Solar", 96)}.json')) for m in SOLAR
        }
        if all(errors.values()):
            write(
                'solar',
                {
                    'lat': [float(a) for a, _ in where],
                    'lon': [float(b) for _, b in where],
                    'slots_per_hour': errors['TiF-V']['values']['slots_per_hour'],
                    'variable': {
                        m: [round(v, 6) for v in errors[m]['values']['variable']] for m in SOLAR[:2]
                    },
                    'start': {m: errors[m]['values']['start'] for m in SOLAR},
                    'mse': {m: errors[m]['mse'] for m in SOLAR},
                },
            )

    def without_calendar(dataset, horizon, closure):
        return (
            f'TiF-V_{dataset}_L96_H{horizon}_s42_bias=True_calendar=False_static_kernel=lowrank'
            f'_variable_closure={closure}'
        )

    closures = {}
    for d in VARIABLE_AXIS:
        for c in ('circular', 'causal', 'symmetric'):
            for h in HORIZONS:
                r = read(files.get(without_calendar(d, h, c)))
                closures.setdefault(d, {}).setdefault(c, {})[h] = r and r['mse']
    write('varclosure', closures)
    if args.probe:
        history(files, args.probe)
        kernel = {}
        for key, run in (
            ('calendar', cell('TiF-V', 'Solar', 96)),
            ('none', without_calendar('Solar', 96, 'circular')),
        ):
            taps = read(os.path.join(args.probe, f'taps_{run}.json'))
            kernel[key] = taps and [layer['share'] for layer in taps['values'].values()]
        if kernel['calendar']:
            write('varkernel', kernel)


if __name__ == '__main__':
    main()

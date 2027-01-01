r"""Rows of the main table of the paper from the result files of seed 42.

    cd <folder of the runs>
    grep -HoE '"(mse|mae)": *[^,}]+' runs*/*_s42*.json | \
        python scripts/paper_main_table.py --errors

It reads `grep -H` lines of the result files on stdin, so nothing runs on the login node. A model
without a result file prints a dash. The best and second best of a row are ranked on the printed
values, so entries that print the same share a mark; a row with a single result is not ranked.

    --errors     Test MSE and MAE, two columns per model, each metric ranked on its own. Without it
                 the skill score 1 - mse / min(mse_zero, mse_persistence), which also needs these
                 two fields in the pattern of grep; a score below zero prints as `<0`.
    --lr <rate>  One learning rate for all baselines instead of the rates of the main table
                 (make_queue.LOWER_RATES). The TiF models have been run at 0.001 only and show these
                 results in every table. Skill scores below zero are printed.
"""

import argparse
import re
import sys

from make_queue import LOWER_RATES

TWO_AXES = ['bias=True', 'pad_end=0', 'patch_len=24', 'static_kernel=lowrank', 'stride=24']
# Column of the table -> options in the file name besides the learning rate; None: not run. Runs of
# PatchTST, iTransformer and TiF without bias=True in their name are an earlier round without
# biases.
# The files of TimesNet have an earlier name of its option `bias`.
COLUMNS = {
    'DLinear': [],
    'TSMixer': ['block_norm=layer', 'd_ff=64', 'revin_affine=False'],
    'TimesNet': ['calendar=True', 'd_ff=64', 'd_model=64', 'embedding_bias=True'],
    'PatchTST': ['bias=True', 'block_norm=batch'],
    'iTransformer': ['bias=True'],
    'U-Cast': [],
    'TiF-T': ['bias=True', 'time_static_kernel=none'],
    'TiF-V': ['bias=True', 'static_kernel=lowrank'],
    'TiF-S': TWO_AXES,
    'TiF-P': TWO_AXES,
}
DEFAULT_RATE = 0.001  # configs/train.yaml; not part of a file name
DATASETS = [
    ('AirQuality', 'Air Quality'),
    ('Atec', 'Atec'),
    ('Meter', 'Meter'),
    ('Temp', 'Temp'),
    ('Wind', 'Wind'),
    ('Traffic-CA', 'Traffic-CA'),
    ('Solar', 'Solar'),
]
HORIZONS = [12, 24, 48, 96]
LINE = re.compile(r'(?:.*/)?([^_/]+)_([^_]+)_L96_H(\d+)_s42(.*)\.json:\s*"(\w+)":\s*(\S+)')


def tags(model, dataset, horizon, rate):
    """What follows the seed in the file name of a run: its options in alphabetical order."""
    if rate is None or model.startswith('TiF'):
        rate = LOWER_RATES.get((model, dataset, horizon), DEFAULT_RATE)
    options = COLUMNS[model] + ([] if rate == DEFAULT_RATE else [f'lr={rate}'])
    return ''.join(f'_{option}' for option in sorted(options))


def marked(scores, best, below=False):
    """The values of one metric in a row as printed, with the marks of the best two."""
    results = [s for s in scores if s]
    ranked = sorted(set(results), key=float, reverse=best is max)
    cells = []
    for score in scores:
        text = score.replace('-', '$-$') if score else '--'
        if below and score and score.startswith('-'):
            text = '$<0$'
        if len(results) > 1 and score == ranked[0]:
            text = f'\\textbf{{{text}}}'
        elif len(results) > 2 and len(ranked) > 1 and score == ranked[1]:
            text = f'\\underline{{{text}}}'
        cells.append(text)
    return cells


def main():
    """Print the rows for LaTeX, and the number of filled cells to stderr."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--lr',
        type=float,
        help='one learning rate for all baselines instead of the rates of the main table',
    )
    parser.add_argument(
        '--errors', action='store_true', help='MSE and MAE instead of the skill score'
    )
    args = parser.parse_args()
    rate = args.lr

    runs = {}
    for line in sys.stdin:
        match = LINE.match(line)
        if match:
            model, dataset, horizon, options, field, value = match.groups()
            runs.setdefault((model, options, dataset, int(horizon)), {})[field] = float(value)

    filled = 0
    for i, (dataset, title) in enumerate(DATASETS):
        if i:
            print('            \\midrule')
        print(f'            \\multirow{{4}}{{*}}{{{title}}}')
        for horizon in HORIZONS:
            row = [
                None
                if options is None
                else runs.get((model, tags(model, dataset, horizon, rate), dataset, horizon))
                for model, options in COLUMNS.items()
            ]
            if args.errors:
                columns = [
                    marked([f'{r[metric]:.3f}' if r else None for r in row], best=min)
                    for metric in ('mse', 'mae')
                ]
                cells = [cell for pair in zip(*columns) for cell in pair]
            else:
                scores = [
                    f"{1 - r['mse'] / min(r['mse_zero'], r['mse_persistence']):.3f}" if r else None
                    for r in row
                ]
                cells = marked(scores, best=max, below=rate is None)
            filled += sum(r is not None for r in row)
            print(f'                & ${horizon}$ & ' + ' & '.join(cells) + ' \\\\')
    print(f'{filled} cells filled', file=sys.stderr)


if __name__ == '__main__':
    main()

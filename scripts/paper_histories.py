"""Print the table of the errors of one TiF-T for every history length, and of its alternatives.

    python scripts/paper_histories.py <data.json of the figure context>

The file comes from sources/collect.py. Bold is the lowest error of a dataset at one length and
underlined the second lowest; entries that print the same value share a mark.
"""

import json
import sys

ROWS = (
    ('separate', 'One model per length'),
    ('filled', 'Full-window model'),
    ('causal', 'Causal fluxer'),
    ('attention', 'Causal attention'),
    ('circular', 'Circular fluxer'),
)
TITLES = {'AirQuality': 'Air Quality', 'Atec': 'Atec', 'Wind': 'Wind'}
STEPS = [str(c) for c in range(16, 97, 16)]


def main():
    """Print the rows in LaTeX."""
    with open(sys.argv[1]) as f:
        data = json.load(f)
    for i, (dataset, errors) in enumerate(data.items()):
        if i:
            print(r'        \midrule')
        shown = {arm: [f'{errors[arm][c]:.3f}' for c in STEPS] for arm, _ in ROWS}
        ranks = [sorted({shown[arm][j] for arm in shown}, key=float) for j in range(len(STEPS))]
        for r, (arm, label) in enumerate(ROWS):
            marked = []
            for j, value in enumerate(shown[arm]):
                mark = {0: r'\textbf{%s}', 1: r'\underline{%s}'}.get(ranks[j].index(value), '%s')
                marked.append(mark % value)
            first = rf'\multirow{{5}}{{*}}{{\textsc{{{TITLES[dataset]}}}}}' if r == 0 else ''
            print(' ' * 8 + ' & '.join([first, label, *marked]).strip(), r'\\')


if __name__ == '__main__':
    main()

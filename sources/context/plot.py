"""Figure context: test MSE at H = 96 when only part of the window is observed.

Shown as the change from a model trained at this length.
"""

import os
import sys

import numpy as np
from matplotlib.colors import FuncNorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import DATASETS, ERROR, WIDTH, cells, colorbar, load, name, plt, save

D, TITLES = load(__file__), dict(DATASETS)
# Key in data.json -> name of the row
ARMS = (
    ('causal', 'Causal fluxer'),
    ('attention', 'Causal attention'),
    ('circular', 'Circular fluxer'),
    ('filled', 'Full-window model'),
)
C = [str(c) for c in range(16, 97, 16)]

# Dataset -> rows of ratios, None where a run is missing
value = {
    k: [
        [
            None
            if not row[a] or row[a].get(c) is None or row['separate'][c] is None
            else row[a][c] / row['separate'][c]
            for c in C
        ]
        for a, _ in ARMS
    ]
    for k, row in D.items()
}
known = [v for rows in value.values() for row in rows for v in row if v is not None]
top = max(1.5, min(4, max(max(known), 1 / min(known))))


def percent(ratio):
    """A ratio as a signed change in percent."""
    change = round(100 * (ratio - 1))
    return f'{change:+d}'.replace('-', '\N{MINUS SIGN}') if change else '0'


# One heat map per dataset
norm = FuncNorm((np.log, np.exp), 1 / top, top, clip=True)
fig = plt.figure(figsize=(WIDTH, 1.5))
left, width, gap = 0.2, 0.254, 0.018
for i, (key, rows) in enumerate(value.items()):
    ax = fig.add_axes([left + i * (width + gap), 0.32, width, 0.44])
    cells(ax, rows, norm, ERROR, percent, size=7)
    ax.set_xticks([c + 0.5 for c in range(len(C))])
    ax.set_xticklabels(C)
    ax.xaxis.tick_top()
    if i == 0:
        ax.set_yticks([r + 0.5 for r in range(len(ARMS))])
        ax.set_yticklabels([t for _, t in ARMS], fontsize=9)
    name(ax, 'abc'[i], TITLES[key], dy=14)
fig.text(left - 0.012, 0.795, 'History (steps)', ha='right', va='center', fontsize=8)
ticks = [t for t in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4) if 1 / top <= t <= top]
bar = colorbar(
    fig, [0.55, 0.165, 0.36, 0.05], norm, ERROR, ticks, 'Change of the test MSE (%)', 'left'
)
bar.set_ticklabels([percent(t) for t in ticks])
save(fig, __file__)

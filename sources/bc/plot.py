"""Figure bc: one TiF-T for every history length.

a: error over that of one model per length. b: cost of reading later patches. c: the kernels.
"""

import os
import sys

import numpy as np
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import (
    DATA,
    DATASETS,
    GRID,
    HISTORY,
    WEIGHT,
    WIDTH,
    cells,
    colorbar,
    load,
    panel,
    plt,
    save,
    taps,
)

D, TITLES = load(__file__), dict(DATASETS)
E, K = D['errors'], D['kernels']
C = list(range(16, 97, 16))
fig = plt.figure(figsize=(WIDTH, 2.0))

# a: range and geometric mean of the error over the shorter histories
a, b = fig.add_axes([0.125, 0.41, 0.255, 0.52]), fig.add_axes([0.475, 0.41, 0.18, 0.52])
for r, (key, row) in enumerate(E.items()):
    for i, arm in enumerate(('causal', 'filled', 'circular')):
        if not row[arm]:
            continue
        x = np.array([row[arm][str(c)] / row['separate'][str(c)] for c in C[:-1]])
        y, look = r + (i - 1) * 0.25, HISTORY[arm]
        a.plot(
            [x.min(), x.max()],
            [y, y],
            color=look['color'],
            lw=1.5,
            alpha=0.55,
            solid_capstyle='round',
            zorder=2,
        )
        a.plot(
            np.exp(np.log(x).mean()),
            y,
            look['marker'],
            color=look['color'],
            mfc=look.get('mfc', look['color']),
            mew=1.1,
            ms=4.8,
            zorder=3,
        )
        print(
            f'[bc] {key} {arm}: geometric mean {np.exp(np.log(x).mean()):.3f}, '
            f'range {x.min():.3f} to {x.max():.3f}, '
            f'at 96 steps {row[arm]["96"] / row["separate"]["96"]:.3f}'
        )
    if r < len(E) - 1:
        a.axhline(r + 0.5, color=GRID, lw=0.7, zorder=0)
a.axvline(1, color='#44546A', lw=0.9, ls=(0, (3, 1.6)), zorder=1)
a.set_ylim(len(E) - 0.5, -0.5)
a.set_yticks(range(len(E)))
a.set_yticklabels([TITLES[k] for k in E], fontsize=9)
a.tick_params(axis='y', length=0)
a.set_xscale('log')
low, high = a.get_xlim()
a.set_xticks([t for t in (0.5, 0.7, 1, 1.5, 2, 3, 4, 6) if low <= t <= high])
a.minorticks_off()
a.xaxis.set_major_formatter(lambda v, _: f'{v:g}')
a.set_xlabel('MSE / model per length', labelpad=2)

# b: the circular closure over the causal one at every length
for key, row in E.items():
    if row['causal'] and row['circular']:
        y = [row['circular'][str(c)] / row['causal'][str(c)] for c in C]
        b.plot(
            C,
            y,
            color=DATA[key],
            marker='o',
            ms=3.6,
            lw=1.5,
            mec='white',
            mew=0.5,
            label=TITLES[key],
        )
        print(f'[bc] {key}: circular / causal', np.round(y, 3).tolist())
b.axhline(1, color='#44546A', lw=0.9, ls=(0, (3, 1.6)), zorder=1)
b.set_yscale('log')
low, high = b.get_ylim()
b.set_yticks([t for t in (1, 1.2, 1.5, 2, 3, 4, 6) if low <= t <= high])
b.minorticks_off()
b.yaxis.set_major_formatter(lambda v, _: f'{v:g}')
b.grid(axis='y', color=GRID, lw=0.7)
b.set_xticks([16, 48, 96])
b.set_xlabel('History (steps)', labelpad=2)
b.set_ylabel('Circular / causal', labelpad=2)

# c: mean kernels of the two closures
mean = {'causal': {}, 'circular': {}}
for arm in ('causal', 'circular'):
    lines = [taps(row[arm], arm == 'circular') for row in K.values() if row[arm]]
    if lines:
        mean[arm] = dict(zip(lines[0][0].tolist(), np.mean([w for _, w in lines], 0)))
offsets = range(-2, 6)
values = [[mean[arm].get(o) for o in offsets] for arm in ('causal', 'circular')]
known = [v for row in values for v in row if v is not None] or [0.8, 1.2]
norm = TwoSlopeNorm(1, min(known), max(known))
c = fig.add_axes([0.765, 0.545, 0.225, 0.28])
cells(c, values, norm, WEIGHT, lambda v: f'{v:.2f}'.lstrip('0'), size=7, rotate=90)
c.axvspan(0, 2, color='#EEF0F2', zorder=0)
c.set_yticks([0.5, 1.5])
c.set_yticklabels(['Causal', 'Circular'], fontsize=8)
c.set_xticks([o + 2.5 for o in offsets])
c.set_xticklabels([f'{o}'.replace('-', '\u2212') for o in offsets], fontsize=8)
c.set_xlabel('Patches back', labelpad=1)
c.text(1, -0.12, 'Later', ha='center', va='bottom', fontsize=8)
c.plot([0.06, 1.94], [-0.06, -0.06], color='black', lw=0.7, clip_on=False)
bar = colorbar(
    fig,
    [0.80, 0.25, 0.16, 0.035],
    norm,
    WEIGHT,
    [t for t in (0.8, 1, 1.2, 1.4) if norm.vmin <= t <= norm.vmax],
    'Weight / uniform',
)

# Panel letters and legends
panel(a, 'a', x=0, dx=-44, dy=0)
panel(b, 'b', x=0, dx=-27, dy=0)
fig.text(0.68, 0.94, 'c', fontsize=9, fontweight='bold', va='bottom')


def look(arm, label):
    """Legend entry of one way to forecast."""
    style = {**HISTORY[arm], 'label': label, 'ls': '-', 'lw': 1.5, 'ms': 4.8, 'mew': 1.1}
    return plt.Line2D([], [], **style)


fig.legend(
    handles=[
        look('causal', 'Causal fluxer'),
        look('circular', 'Circular fluxer'),
        look('filled', 'Full-window model'),
    ],
    ncol=3,
    loc='lower center',
    bbox_to_anchor=(0.36, 0.085),
    columnspacing=1.2,
    handletextpad=0.4,
    handlelength=1.6,
)
fig.legend(
    handles=[
        plt.Line2D(
            [],
            [],
            color=DATA[k],
            lw=1.6,
            marker='o',
            ms=3.6,
            mec='white',
            mew=0.5,
            label=TITLES[k],
        )
        for k in E
    ],
    ncol=3,
    loc='lower center',
    bbox_to_anchor=(0.36, -0.025),
    columnspacing=1.2,
    handletextpad=0.4,
    handlelength=1.6,
)
save(fig, __file__)

"""Figure swap: test MSE after the attention layer is replaced by the fluxer, over that before.

a: both replacements in the same cell. b: every cell of each replacement.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import DATA, DATASETS, GRID, HORIZONS, MARKS, WIDTH, load, panel, plt, save

D = load(__file__)
PAIRS = (('TiF-V', 'iTransformer'), ('TiF-T', 'PatchTST'))

LOWER, HIGHER = '#5B6770', '#C0562B'  # of the discs in b


def stretch(ratio):
    """Axis of a: square root of the logarithm, which spreads the cells near 1."""
    x = np.log(np.maximum(ratio, 1e-3))
    return np.sign(x) * np.sqrt(np.abs(x))


def shrink(x):
    """The inverse of stretch."""
    return np.exp(np.sign(x) * np.square(x))


def area(ratio):
    """Area of the disc of a change."""
    return 9 + 95 * min(abs(np.log2(ratio)), 1.2)


# TiF model -> {(dataset, horizon): ratio}, without the cells where a run is missing
ratio = {
    ours: {
        (k, h): D[ours][k][str(h)] / D[host][k][str(h)]
        for k, _ in DATASETS
        for h in HORIZONS
        if D[ours][k][str(h)] is not None and D[host][k][str(h)] is not None
    }
    for ours, host in PAIRS
}
fig = plt.figure(figsize=(WIDTH, 2.25))

# a: one point per cell
a = fig.add_axes([0.085, 0.345, 0.43, 0.58])
for (k, h), x in ratio['TiF-T'].items():
    if (k, h) in ratio['TiF-V']:
        a.plot(
            x,
            ratio['TiF-V'][k, h],
            MARKS[h],
            color=DATA[k],
            ms=4.8,
            mec='white',
            mew=0.5,
            zorder=4,
            clip_on=False,
        )
xs, ys = list(ratio['TiF-T'].values()), list(ratio['TiF-V'].values())
low = [min(v) / 1.06 for v in (xs, ys)]
high = [max(max(v), 1) * 1.02 for v in (xs, ys)]
a.set_xscale('function', functions=(stretch, shrink))
a.set_yscale('function', functions=(stretch, shrink))
a.set_xlim(low[0], high[0])
a.set_ylim(low[1], high[1])
a.fill_between([low[0], 1], low[1], 1, color='#EEF3F6', lw=0, zorder=0)
a.axvline(1, color='#44546A', lw=0.9, ls=(0, (3, 1.6)), zorder=2)
a.axhline(1, color='#44546A', lw=0.9, ls=(0, (3, 1.6)), zorder=2)
for axis, lo, hi in ((a.xaxis, low[0], high[0]), (a.yaxis, low[1], high[1])):
    axis.set_ticks([t for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2) if lo <= t <= hi])
    axis.set_major_formatter(lambda v, _: f'{v:g}')
a.grid(color=GRID, lw=0.7)
a.tick_params(pad=2)
a.set_xlabel('TiF-T / PatchTST', labelpad=2)
a.set_ylabel('TiF-V / iTransformer', labelpad=2)
a.text(0.03, 0.04, 'Both lower', transform=a.transAxes, ha='left', va='bottom')
panel(a, 'a', x=0, dx=-34, dy=0)

# b: the size of a dot is the change; open dots are higher errors
block = 5.6
b = fig.add_axes([0.66, 0.285, 0.33, 0.565])
b.axis('off')
b.set_xlim(-0.6, 2 * block - 1.9)
b.set_ylim(len(DATASETS) - 0.45, -0.6)
for g, (ours, _) in enumerate(PAIRS):
    for r, (k, _) in enumerate(DATASETS):
        for c, h in enumerate(HORIZONS):
            if (k, h) in ratio[ours]:
                v = ratio[ours][k, h]
                b.scatter(
                    g * block + c,
                    r,
                    s=area(v),
                    color=LOWER if v < 1 else 'white',
                    edgecolor=LOWER if v < 1 else HIGHER,
                    lw=0.9,
                    zorder=3,
                    clip_on=False,
                )
    for c, h in enumerate(HORIZONS):
        b.text(g * block + c, -0.75, h, ha='center', va='bottom', fontsize=8)
    n = sum(v < 1 for v in ratio[ours].values())
    b.text(g * block + 1.5, -1.55, ours, ha='center', va='bottom', fontweight='bold')
    b.text(
        g * block + 1.5,
        len(DATASETS) - 0.3,
        f'{n}/{len(ratio[ours])} lower',
        ha='center',
        va='top',
        fontsize=9,
    )
for r, (_, title) in enumerate(DATASETS):
    b.text(-0.95, r, title, ha='right', va='center', fontsize=9)
fig.text(0.535, 0.925, 'b', fontsize=9, fontweight='bold', va='bottom')

# Legends: datasets above, horizons and sizes of the discs below
handles = [
    plt.Line2D([], [], marker='o', ls='', color=DATA[k], ms=5, mec='white', mew=0.5, label=t)
    for k, t in DATASETS
]
fig.legend(
    handles=handles,
    ncol=7,
    loc='lower center',
    bbox_to_anchor=(0.5, 0.065),
    columnspacing=1.2,
    handletextpad=0.05,
)
handles = [
    plt.Line2D([], [], marker=MARKS[h], ls='', color='#5B6770', ms=4.6, label=f'$H={h}$')
    for h in HORIZONS
]
fig.legend(
    handles=handles,
    ncol=4,
    loc='lower left',
    bbox_to_anchor=(0.03, -0.03),
    columnspacing=0.9,
    handletextpad=0.05,
)
handles = [
    plt.scatter([], [], s=area(1 - c / 100), color=LOWER, lw=0.9, label=f'\u2212{c}%')
    for c in (10, 50)
]
handles.append(plt.scatter([], [], s=area(1.1), fc='white', ec=HIGHER, lw=0.9, label='+10%'))
fig.legend(
    handles=handles,
    ncol=3,
    loc='lower right',
    bbox_to_anchor=(0.995, -0.03),
    columnspacing=1.2,
    handletextpad=0.1,
)
save(fig, __file__)
for ours, host in PAIRS:
    print(
        f'[swap] {ours}/{host}: lower in',
        sum(v < 1 for v in ratio[ours].values()),
        'of',
        len(ratio[ours]),
        'lowest',
        round(min(ratio[ours].values()), 3),
    )

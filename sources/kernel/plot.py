"""Figure kernel: weight of each tap of the two TiF-T trained at every position.

Shown over the weight of a flat kernel: means on top, one row per dataset below.
"""

import os
import sys

import numpy as np
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import CAUSAL, CIRCULAR, DATASETS, WEIGHT, WIDTH, cells, colorbar, load, plt, save, taps

D, TITLES = load(__file__), dict(DATASETS)
offsets = list(range(-2, 6))
# Closure -> weight [dataset, offset], None where there is none
table = {
    arm: [
        [None] * len(offsets)
        if not row[arm]
        else [dict(zip(*map(list, taps(row[arm], arm == 'circular')))).get(o) for o in offsets]
        for row in D.values()
    ]
    for arm in ('causal', 'circular')
}
known = [v for rows in table.values() for row in rows for v in row if v is not None]
norm = TwoSlopeNorm(1, min(known), max(known))
fig = plt.figure(figsize=(WIDTH, 2.2))
# Means over the datasets
left, width = 0.2, 0.79
top = fig.add_axes([left, 0.785, width, 0.195])
top.axvspan(0, 2, color='#EEF0F2', lw=0, zorder=0)
top.axhline(0, color='black', lw=0.8)
for arm, color, dx in (('causal', CAUSAL, -0.16), ('circular', CIRCULAR, 0.16)):
    column = [[row[i] for row in table[arm] if row[i] is not None] for i in range(len(offsets))]
    for i, v in enumerate(column):
        if v:
            top.bar(i + 0.5 + dx, np.mean(v) - 1, width=0.3, color=color, lw=0, zorder=3)
    print(
        f'[kernel] {arm}:', {o: round(float(np.mean(v)), 3) for o, v in zip(offsets, column) if v}
    )
top.set_xlim(0, len(offsets))
top.set_xticks([])
top.spines['bottom'].set_visible(False)
top.locator_params(axis='y', nbins=4)
top.text(-0.075, 0.5, 'Mean \u2212 1', transform=top.transAxes, ha='right', va='center', fontsize=9)
top.text(
    0.06,
    0.96,
    'Later patches',
    transform=top.get_xaxis_transform(),
    ha='left',
    va='top',
    fontsize=8,
)

# One row per dataset
for arm, color, bottom in (('causal', CAUSAL, 0.545), ('circular', CIRCULAR, 0.30)):
    ax = fig.add_axes([left, bottom, width, 0.215])
    ax.axvspan(0, 2, color='#EEF0F2', lw=0, zorder=0)
    cells(ax, table[arm], norm, WEIGHT, lambda v: f'{v:.2f}', size=8)
    ax.set_yticks([r + 0.5 for r in range(len(D))])
    ax.set_yticklabels([TITLES[k] for k in D], fontsize=9)
    ax.plot(
        [-0.158, -0.158],
        [0.02, 0.98],
        transform=ax.transAxes,
        color=color,
        lw=2.6,
        clip_on=False,
        solid_capstyle='butt',
    )
    ax.text(
        -0.185,
        0.5,
        arm.capitalize(),
        transform=ax.transAxes,
        rotation=90,
        ha='right',
        va='center',
        fontweight='bold',
        fontsize=9,
    )
ax.set_xticks([i + 0.5 for i in range(len(offsets))])
ax.set_xticklabels([f'{o}'.replace('-', '\u2212') for o in offsets])
ax.set_xlabel('Patches back from the output (negative: later)', labelpad=2)

# Legend and color bar
handles = [
    plt.Rectangle((0, 0), 1, 1, color=c, lw=0, label=f'{a} mean')
    for a, c in (('Causal', CAUSAL), ('Circular', CIRCULAR))
]
fig.legend(
    handles=handles,
    ncol=2,
    loc='lower left',
    bbox_to_anchor=(0.13, -0.02),
    columnspacing=1.2,
    handletextpad=0.5,
    handlelength=1.2,
)
colorbar(
    fig,
    [0.765, 0.082, 0.225, 0.032],
    norm,
    WEIGHT,
    [t for t in (0.7, 0.8, 1, 1.2, 1.4, 1.6) if norm.vmin <= t <= norm.vmax],
    'Weight / uniform',
    'left',
)
save(fig, __file__)

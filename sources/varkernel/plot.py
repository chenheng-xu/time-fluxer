"""Figure varkernel: share of the mixing weight of TiF-V at each offset between variables.

On Solar at H = 96, over that of a flat kernel, as the mean over the test set and the layers.
'calendar' has the four calendar tokens after the variables, 'none' is the same model without them.
a: all offsets by rank. b: the offsets around zero.
"""

import os
import sys

import numpy as np
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import GRID, WIDTH, cells, colorbar, load, mpl, panel, plt, save

D = load(__file__)
PURPLES = mpl.colors.LinearSegmentedColormap.from_list(
    'share', ['#F3EDF8', '#C9B4DE', '#8E68B4', '#532F80']
)
# Key in data.json -> color, line style, label
LOOK = {'calendar': ('#7952B3', '-', 'With calendar tokens'), 'none': ('#2A93A0', '-', 'Without')}

# Key -> {offset: weight over that of a flat kernel}
ratio = {}
for key in LOOK:
    if D[key]:
        share = np.array(D[key])
        r = share.mean(0) * share.shape[1]
        n = len(r)
        offset = (np.arange(n) + n // 2) % n - n // 2
        ratio[key] = dict(zip(offset.tolist(), r.tolist()))
        top = sorted(ratio[key].items(), key=lambda t: -t[1])[:6]
        print(
            f'[varkernel] {key}: N {n}, largest at',
            [(o, round(v, 2)) for o, v in top],
            'share of -4..-1',
            round(float(share.mean(0)[-4:].sum()), 4),
            'per layer',
            [round(float(s[-4:].sum()), 4) for s in share],
            'largest elsewhere',
            round(max(v for o, v in ratio[key].items() if not -4 <= o <= -1), 2),
        )
fig = plt.figure(figsize=(WIDTH, 1.65))

# a: the weights in descending order
a = fig.add_axes([0.085, 0.37, 0.33, 0.55])
for key, values in ratio.items():
    y = np.sort(list(values.values()))[::-1]
    color, style, label = LOOK[key]
    a.plot(
        np.arange(1, len(y) + 1),
        y,
        color=color,
        ls=style,
        lw=1.6,
        label=label,
        zorder=3 if key == 'calendar' else 2,
    )
    if key == 'calendar':
        a.plot(range(1, 5), y[:4], 'o', color=color, ms=4.8, mec='white', mew=0.6, zorder=4)
        a.annotate(
            'The four calendar offsets',
            (4, y[3]),
            xytext=(8, 6),
            textcoords='offset points',
            fontsize=8,
            va='bottom',
        )
a.axhline(1, color='#44546A', lw=0.9, ls=(0, (3, 1.6)), zorder=1)
a.set_xscale('log')
a.set_yscale('log')
a.minorticks_off()
a.grid(axis='y', color=GRID, lw=0.7)
low, high = a.get_ylim()
a.set_yticks([t for t in (0.5, 1, 2, 5, 10, 20, 50) if low <= t <= high])
a.yaxis.set_major_formatter(lambda v, _: f'{v:g}')
a.set_xticks([1, 10, 100, 1000])
a.xaxis.set_major_formatter(lambda v, _: f'{v:g}')
a.set_xlabel('Offsets, by rank', labelpad=2)
a.set_ylabel('Weight / uniform', labelpad=2)

# b: the 16 offsets around zero, with a frame around those of the calendar tokens
near = list(range(-8, 8))
rows = [[ratio[k].get(o) for o in near] if k in ratio else [None] * 16 for k in LOOK]
known = [v for row in rows for v in row if v is not None]
norm = LogNorm(min(min(known), 1), max(known))
b = fig.add_axes([0.56, 0.52, 0.435, 0.34])
cells(b, rows, norm, PURPLES, lambda v: f'{v:.1f}' if v < 9.95 else f'{v:.0f}', size=8, rotate=90)
for c in range(4, 8):
    b.add_patch(plt.Rectangle((c, 0), 1, 1, fill=False, ec='black', lw=1.1, zorder=5))
b.set_yticks([0.5, 1.5])
b.set_yticklabels(['With', 'Without'], fontsize=9)
b.set_xticks([i + 0.5 for i in range(0, 16, 2)])
b.set_xticklabels([f'{o}'.replace('-', '\u2212') for o in near[::2]])
b.set_xlabel('Offset between variables', labelpad=1)
colorbar(
    fig,
    [0.70, 0.215, 0.26, 0.045],
    norm,
    PURPLES,
    [t for t in (1, 2, 5, 10, 20, 50) if norm.vmin <= t <= norm.vmax],
    'Weight / uniform',
    'left',
)

# Panel letters and legend
panel(a, 'a', x=0, dx=-32, dy=0)
fig.text(0.475, 0.925, 'b', fontsize=9, fontweight='bold', va='bottom')
fig.legend(
    *a.get_legend_handles_labels(),
    ncol=2,
    loc='lower center',
    bbox_to_anchor=(0.29, -0.035),
    columnspacing=1.4,
    handletextpad=0.5,
    handlelength=1.6,
)
save(fig, __file__)

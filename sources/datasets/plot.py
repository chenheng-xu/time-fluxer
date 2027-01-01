"""Figure datasets: structure of the seven datasets on both axes, from the training part of each.

a: principal components of the variables. b: correlations between variables. c: autocorrelation.
data.json comes from sources/datasets/data.py.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import DATA, DATASETS, GRID, WIDTH, colorbar, load, mpl, panel, plt, save

D = load(__file__)
order = ['AirQuality', 'Atec', 'Meter', 'Temp', 'Wind', 'Solar', 'Traffic-CA']
titles = dict(DATASETS)
SIGNED = mpl.colors.LinearSegmentedColormap.from_list(
    'signed', ['#4F98A8', '#C6DDE2', '#F7F7F4', '#CDBBDF', '#6C459A']
)
fig = plt.figure(figsize=(WIDTH, 2.2))

# a: cumulative variance, with a dot at 90%
a = fig.add_axes([0.085, 0.365, 0.265, 0.57])
for key in order:
    c = np.asarray(D[key]['cumulative'])
    size = D[key]['C']
    a.plot(c[:, 0] / size, c[:, 1], color=DATA[key], lw=1.6, label=titles[key])
    a.plot(
        c[np.argmax(c[:, 1] >= 0.9), 0] / size,
        0.9,
        'o',
        color=DATA[key],
        ms=4.8,
        mec='white',
        mew=0.6,
        zorder=5,
    )
a.axhline(0.9, color='#44546A', lw=0.8, ls=(0, (3, 1.6)), zorder=0)
a.axhline(0.5, color=GRID, lw=0.8, zorder=0)
a.set_xscale('log')
a.set_xlim(1e-4, 1)
a.set_xticks([1e-4, 1e-2, 1])
a.set_xticklabels(['0.01%', '1%', '100%'])
a.minorticks_off()
a.set_ylim(0, 1.03)
a.set_yticks([0, 0.5, 0.9])
a.set_yticklabels(['0', '0.5', '0.9'])
a.set_xlabel('Components, share of $C$', labelpad=2)
a.set_ylabel('Cumulative variance', labelpad=2)
panel(a, 'a', x=0, dx=-32, dy=0)

# b: density of the correlation of all pairs of variables
b = fig.add_axes([0.485, 0.365, 0.215, 0.57])
for i, key in enumerate(order):
    y = np.asarray(D[key]['density'])
    x = np.linspace(-0.995, 0.995, len(y))
    y = 0.44 * y / y.max()
    shown = y > 0.004
    b.fill_between(x[shown], i - y[shown], i + y[shown], color=DATA[key], alpha=0.75, lw=0)
b.axvline(0, color='#B9C2C8', lw=0.8, zorder=0)
b.set_xlim(-1, 1)
b.set_xticks([-1, 0, 1])
b.set_xticklabels(['\u22121', '0', '1'])
b.set_ylim(len(order) - 0.45, -0.55)
b.set_yticks(range(len(order)))
b.set_yticklabels([titles[k] for k in order], fontsize=9)
b.tick_params(axis='y', length=0)
b.spines['left'].set_visible(False)
b.set_xlabel('Pairwise correlation', labelpad=2)
panel(b, 'b', x=0, dx=-52, dy=0)

# c: median autocorrelation of the variables at every lag
c = fig.add_axes([0.745, 0.365, 0.235, 0.57])
acf = np.array([D[k]['acf'] for k in order])
norm = mpl.colors.Normalize(-1, 1)
c.pcolormesh(
    np.arange(0.5, acf.shape[1] + 1),
    np.arange(-0.5, len(order)),
    acf,
    cmap=SIGNED,
    norm=norm,
    rasterized=False,
    lw=0,
)
for r in range(1, len(order)):
    c.axhline(r - 0.5, color='white', lw=2)
c.set_ylim(len(order) - 0.5, -0.5)
c.set_yticks([])
c.set_xlim(0.5, 96.5)
c.set_xticks([1, 24, 48, 72, 96])
c.set_xlabel('Lag (steps)', labelpad=2)
for side in ('left', 'bottom'):
    c.spines[side].set_visible(False)
panel(c, 'c', x=0, dx=-2, dy=0)
colorbar(fig, [0.80, 0.115, 0.18, 0.032], norm, SIGNED, [-1, 0, 1], 'Median ACF', 'left')
fig.legend(
    *a.get_legend_handles_labels(),
    ncol=4,
    loc='lower left',
    bbox_to_anchor=(0.0, -0.025),
    columnspacing=1.0,
    handletextpad=0.4,
    handlelength=1.3,
    labelspacing=0.25,
)
save(fig, __file__)

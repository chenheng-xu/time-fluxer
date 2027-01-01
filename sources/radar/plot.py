"""Figure radar: accuracy per dataset.

The lowest MSE of a cell divided by that of the model, averaged over the four horizons. While runs
are missing, over the horizons that a model has; a model without any result on a dataset is left
out.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import DATASETS, HORIZONS, MODELS, OURS, line, load, plt, save

D = load(__file__)
BANDS = ['#BFE0EC', '#F3DBB6', '#D1E4BA', '#F4D4C8', '#DCCDED', '#C9DBEA', '#BFE3D8']
models = [m for m in MODELS if all(any(v is not None for v in d.values()) for d in D[m].values())]
angle = np.pi / 2 - 2 * np.pi * np.arange(len(DATASETS)) / len(DATASETS)
radius = {}
for key, _ in DATASETS:
    for m in models:
        ratios = []
        for h in map(str, HORIZONS):
            row = {k: D[k][key][h] for k in models}
            if row[m] is not None:
                ratios.append(min(v for v in row.values() if v is not None) / row[m])
        radius[m, key] = np.mean(ratios)

fig = plt.figure(figsize=(2.75, 3.2))
ax = fig.add_axes([0.015, 0.17, 0.97, 0.83])
ax.set_aspect('equal')
ax.axis('off')
ax.set_xlim(-1.2, 1.2)
ax.set_ylim(-1.2, 1.2)

# Rings, spokes and the band with the names of the datasets
full = np.linspace(0, 2 * np.pi, 361)
for r in (0.25, 0.5, 0.75, 1):
    ax.plot(r * np.cos(full), r * np.sin(full), color='#D8DDE2', lw=0.8, zorder=1)
for a in angle:
    ax.plot([0, np.cos(a)], [0, np.sin(a)], color='#D8DDE2', lw=0.8, zorder=1)
half = np.pi / len(DATASETS)
for a, color, (_, title) in zip(angle, BANDS, DATASETS):
    t = np.linspace(a - half + 0.02, a + half - 0.02, 60)
    ax.fill(
        np.r_[1.04 * np.cos(t), 1.18 * np.cos(t[::-1])],
        np.r_[1.04 * np.sin(t), 1.18 * np.sin(t[::-1])],
        color=color,
        lw=0,
        zorder=2,
    )
    turn = np.degrees(a) - 90
    ax.text(
        1.11 * np.cos(a),
        1.11 * np.sin(a),
        title,
        fontsize=9,
        ha='center',
        va='center',
        rotation=turn + 180 if np.sin(a) < -0.5 else turn,
        rotation_mode='anchor',
        zorder=5,
    )

# One polygon per model; TiF-T, the weakest variant, is left out
shown = [m for m in models if m != 'TiF-T']
for m in reversed(shown):
    r = np.array([radius[m, key] for key, _ in DATASETS])
    x, y = r * np.cos(angle), r * np.sin(angle)
    ours = m in OURS
    if m == 'TiF-P':
        ax.fill(x, y, color=MODELS[m][0], alpha=0.08, lw=0, zorder=2)
    ax.plot(
        np.r_[x, x[0]],
        np.r_[y, y[0]],
        **line(
            m,
            lw=1.8 if ours else 1.1,
            ms=5 if ours else 4,
            mec='white' if ours else MODELS[m][0],
            mew=0.7,
            zorder=7 if m == 'TiF-P' else 6 if ours else 4,
        ),
    )
for r in (0.25, 0.5, 0.75, 1):
    a = np.pi / 2 + 0.2 if r == 1 else np.pi / 2 + 0.24
    ax.text(
        r * np.cos(a),
        r * np.sin(a),
        f'{r:g}',
        fontsize=8,
        ha='center',
        va='center',
        zorder=8,
        bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.8),
    )
handles, labels = ax.get_legend_handles_labels()
fig.legend(
    handles[::-1],
    labels[::-1],
    ncol=3,
    loc='lower center',
    bbox_to_anchor=(0.5, 0),
    columnspacing=0.8,
    handletextpad=0.35,
    handlelength=1.15,
    labelspacing=0.3,
    borderpad=0.1,
)
save(fig, __file__)

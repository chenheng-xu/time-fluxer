"""Figure horizons: test MSE of every model over that of the best baseline of the cell.

a: a map of all cells, with a dot at the lowest error. b: geometric mean per model.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import DATASETS, HORIZONS, MODELS, OURS, WIDTH, load, mpl, panel, plt, save

D = load(__file__)
ROWS = [
    ['TiF-S', 'TiF-V', 'TiF-P', 'TiF-T'],
    ['iTransformer', 'TSMixer', 'PatchTST', 'TimesNet', 'U-Cast', 'DLinear'],
]
GAP_ROW, GAP_COLUMN = 0.35, 0.45  # between ours and the baselines and between datasets, in cells
SPAN = np.log(2)  # the colors end at half and at twice the best baseline
MAP = mpl.colors.LinearSegmentedColormap.from_list(
    'lead', ['#1F6F78', '#63A6A8', '#B9D9D6', '#F6F5F1', '#F3D3B8', '#E09E77', '#B95C45']
)


def shade(ratio):
    """Position of a ratio in the color map.

    Square root of the logarithm, so that a lead of a few percent is visible next to one of a half.
    """
    x = np.clip(np.log(ratio) / SPAN, -1, 1)
    return (1 + np.sign(x) * np.sqrt(np.abs(x))) / 2


# Model -> MSE [dataset, horizon], nan where a run is missing
mse = {
    m: np.array([[D[m][d][str(h)] for h in HORIZONS] for d, _ in DATASETS], float) for m in MODELS
}
reference = np.nanmin([mse[m] for m in ROWS[1]], 0)
lowest = np.nanmin([mse[m] for m in MODELS], 0)
place = {m: i + (GAP_ROW if m not in OURS else 0) for i, m in enumerate(sum(ROWS, []))}
height = len(place) + GAP_ROW
width = len(DATASETS) * len(HORIZONS) + (len(DATASETS) - 1) * GAP_COLUMN

fig = plt.figure(figsize=(WIDTH, 2.33))
bottom, top = 0.232, 0.89
ax = fig.add_axes([0.15, bottom, 0.69, top - bottom])
side = fig.add_axes([0.862, bottom, 0.135, top - bottom])

# a: the map
for m, y in place.items():
    for i in range(len(DATASETS)):
        for j in range(len(HORIZONS)):
            x = i * (len(HORIZONS) + GAP_COLUMN) + j
            r = mse[m][i, j] / reference[i, j]
            ax.add_patch(
                plt.Rectangle(
                    (x, y),
                    1,
                    1,
                    fc=MAP(shade(r)) if np.isfinite(r) else '#EDEDED',
                    ec='white',
                    lw=0.8,
                )
            )
            if mse[m][i, j] == lowest[i, j]:
                ax.plot(x + 0.5, y + 0.5, 'o', ms=3, color='black', mew=0)
ax.set_xlim(0, width)
ax.set_ylim(height, 0)
ax.set_xticks([])
for i, (_, title) in enumerate(DATASETS):
    x = i * (len(HORIZONS) + GAP_COLUMN)
    ax.text(x + len(HORIZONS) / 2, -0.25, title, ha='center', va='bottom', fontsize=8)
    ax.text(x + 0.1, height + 0.2, '12', ha='left', va='top', fontsize=8)
    ax.text(x + len(HORIZONS) - 0.1, height + 0.2, '96', ha='right', va='top', fontsize=8)
for a in (ax, side):
    a.set_yticks([y + 0.5 for y in place.values()])
    a.tick_params(length=0, pad=3)
    for spine in a.spines.values():
        spine.set_visible(False)
ax.set_yticklabels(list(place), fontsize=9)
for label in ax.get_yticklabels()[: len(OURS)]:
    label.set_fontweight('bold')

# b: the geometric means
mean = {m: float(np.exp(np.nanmean(np.log(mse[m] / reference)))) for m in place}
side.set_yticklabels([])
side.set_ylim(height, 0)
side.set_xlim(0.78, 2.12)
side.set_xscale('log')
side.minorticks_off()
side.axvline(1, color='#44546A', lw=0.9, zorder=1)
for m, y in place.items():
    side.plot(
        [1, mean[m]],
        [y + 0.5] * 2,
        color=MAP(shade(mean[m])),
        lw=5,
        solid_capstyle='butt',
        zorder=2,
    )
    side.text(
        max(mean[m], 1) * 1.05,
        y + 0.5,
        f'{mean[m]:.2f}',
        ha='left',
        va='center',
        fontsize=8,
        fontweight='bold' if m in OURS else 'normal',
    )
side.set_xticks([])
side.text(
    0.5,
    1.005,
    'Geometric\nmean',
    transform=side.transAxes,
    ha='center',
    va='bottom',
    fontsize=8,
    linespacing=1,
)

# Color bar and legend
box = fig.add_axes([0.45, 0.075, 0.27, 0.036])
box.imshow(np.linspace(0, 1, 256)[None], aspect='auto', cmap=MAP, extent=(0, 1, 0, 1))
ticks = [0.5, 0.7, 0.9, 1, 1.1, 1.4, 2]
box.set_xticks([shade(t) for t in ticks])
box.set_xticklabels([f'{t:g}' for t in ticks])
box.set_yticks([])
box.tick_params(length=2, pad=1.5)
for spine in box.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(0.5)
fig.text(0.44, 0.092, 'Test MSE / best baseline', ha='right', va='center')
fig.legend(
    handles=[
        plt.Line2D([], [], ls='', marker='o', ms=3.4, color='black', label='Lowest in the cell')
    ],
    loc='center left',
    bbox_to_anchor=(0.735, 0.092),
    handletextpad=0.1,
    borderpad=0,
)
panel(ax, 'a', x=0, y=1, dx=-59, dy=4)
panel(side, 'b', x=0, y=1, dx=-3, dy=4)
print(
    '[horizons] geometric mean of MSE / best baseline:', {m: round(v, 3) for m, v in mean.items()}
)
print(
    '[horizons] cells below the best baseline:',
    {m: int(np.nansum(mse[m] < reference)) for m in OURS},
    'lowest:',
    {m: int(np.nansum(mse[m] == lowest)) for m in place},
)
save(fig, __file__)

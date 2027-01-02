"""Figure solar: test MSE of TiF-V over that of iTransformer on Solar at H = 96.

a: at every plant. b: its distribution. c: by the local time at which the forecast starts.
states.json holds the boundaries of the US states (Census Bureau) in the projection below.
"""

import json
import os
import sys

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import FuncNorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import GRID, MODELS, WIDTH, colorbar, line, load, mpl, panel, plt, save

D = load(__file__)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'states.json')) as f:
    STATES = json.load(f)


def albers(lat, lon, p1=29.5, p2=45.5, p0=37.5, l0=-96):
    """Albers equal-area projection of the contiguous United States."""
    lat, lon, p1, p2, p0, l0 = map(np.radians, (np.asarray(lat), np.asarray(lon), p1, p2, p0, l0))
    n = (np.sin(p1) + np.sin(p2)) / 2
    rho = [np.sqrt(np.cos(p1) ** 2 + 2 * n * np.sin(p1) - 2 * n * np.sin(p)) / n for p in (lat, p0)]
    return rho[0] * np.sin(n * (lon - l0)), rho[1] - rho[0] * np.cos(n * (lon - l0))


x, y = albers(D['lat'], D['lon'])
ours, host = (np.array(D['variable'][m]) for m in ('TiF-V', 'iTransformer'))
ratio = ours / host
top = float(np.clip(np.exp(np.abs(np.log(np.percentile(ratio, [1, 99]))).max()), 1.5, 4))
norm = FuncNorm((np.log, np.exp), 1 / top, top, clip=True)
# Dots need more contrast than cells, so this is a stronger version of style.ERROR.
strong = mpl.colors.LinearSegmentedColormap.from_list(
    'strong', ['#24566A', '#5B94A8', '#B4CFD8', '#EFEDE6', '#E8BE92', '#C97F42', '#9A4E17']
)
# A wide scale has no room for the ticks between the powers of two
steps = (0.25, 0.5, 1, 2, 4) if top > 2.5 else (0.5, 0.7, 1, 1.4, 2)
ticks = [t for t in steps if 1 / top <= t <= top]

fig = plt.figure(figsize=(WIDTH, 1.8))

# a: the map; the plants with the largest changes are drawn last
ax = fig.add_axes([0.005, 0.245, 0.385, 0.70])
ax.set_aspect('equal')
ax.axis('off')
ax.add_collection(
    LineCollection([np.array(s) for s in STATES], colors='#B9C2C8', linewidths=0.45, zorder=1)
)
order = np.argsort(np.abs(np.log(ratio)))
ax.scatter(
    x[order],
    y[order],
    c=ratio[order],
    s=2.4,
    lw=0,
    cmap=strong,
    norm=norm,
    zorder=2,
    rasterized=True,
)
ax.set_xlim(-0.38, 0.365)
ax.set_ylim(-0.222, 0.255)
panel(ax, 'a', x=0, dx=2, dy=-4)
colorbar(fig, [0.075, 0.205, 0.25, 0.04], norm, strong, ticks, 'Plant MSE, TiF-V / iTransformer')


# b: the histogram of the ratios
ax = fig.add_axes([0.465, 0.375, 0.175, 0.55])
edges = np.exp(
    np.linspace(np.log(max(ratio.min(), 1 / top / 1.3)), np.log(min(ratio.max(), top * 1.3)), 34)
)
count, _ = np.histogram(ratio, edges)
ax.bar(
    edges[:-1],
    count,
    np.diff(edges),
    align='edge',
    color=strong(norm(np.sqrt(edges[1:] * edges[:-1]))),
    ec='white',
    lw=0.25,
)
ax.axvline(1, color='#44546A', lw=0.9, ls=(0, (3, 1.6)))
ax.set_xscale('log')
ax.minorticks_off()
ax.set_xticks([t for t in (0.25, 0.5, 1, 2) if edges[0] <= t <= edges[-1]])
ax.xaxis.set_major_formatter(lambda v, _: f'{v:g}')
ax.locator_params(axis='y', nbins=4)
ax.set_xlabel('MSE ratio', labelpad=2)
ax.set_ylabel('Plants', labelpad=2)
ax.text(
    0.97,
    1.0,
    f'{100 * np.mean(ratio < 1):.0f}% of plants below 1',
    transform=ax.transAxes,
    ha='right',
    va='bottom',
    fontsize=8,
)
panel(ax, 'b', x=0, dx=-30, dy=0)


# c: the error by the hour of the start
ax = fig.add_axes([0.745, 0.375, 0.24, 0.55])
hours = np.arange(len(D['start']['TiF-V'])) / D['slots_per_hour']
gap = np.array(D['start']['iTransformer']) - np.array(D['start']['TiF-V'])
for m, look in (
    ('TSMixer', dict(lw=1, ls='--')),
    ('TiF-P', dict(lw=1.2)),
    ('iTransformer', dict(lw=1.8)),
    ('TiF-V', dict(lw=1.8)),
):
    ax.plot(hours, D['start'][m], **line(m, marker='', **{'ls': '-', **look}))
ax.fill_between(
    hours,
    D['start']['TiF-V'],
    D['start']['iTransformer'],
    where=gap > 0,
    color=MODELS['TiF-V'][0],
    alpha=0.32,
    lw=0,
    zorder=1,
)
ax.axvspan(5, 8, color='#F6EBD3', lw=0, zorder=0)
ax.text(
    6.5, 0.985, 'Sunrise', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8
)
ax.set_ylim(
    0, 1.13 * max(max(D['start'][m]) for m in ('TSMixer', 'TiF-P', 'iTransformer', 'TiF-V'))
)
ax.locator_params(axis='y', nbins=5)
ax.grid(axis='y', color=GRID, lw=0.7)
ax.set_xlim(0, 24)
ax.set_xticks([0, 6, 12, 18, 24])
ax.set_xlabel('Forecast start (hour)', labelpad=2)
ax.set_ylabel('Test MSE', labelpad=2)
ax.tick_params(pad=2)
panel(ax, 'c', x=0, dx=-30, dy=0)
handles, labels = ax.get_legend_handles_labels()
fig.legend(
    handles[::-1],
    labels[::-1],
    ncol=4,
    loc='lower right',
    bbox_to_anchor=(1.005, -0.03),
    columnspacing=1.1,
    handletextpad=0.4,
    handlelength=1.6,
    borderpad=0,
)
save(fig, __file__)

# Numbers for the text
lat = np.array(D['lat'])
by_latitude = [np.corrcoef(lat, np.log(v))[0, 1] for v in (ours, host)]
print(
    f'[solar] correlation of log MSE with latitude: TiF-V {by_latitude[0]:.2f}, '
    f'iTransformer {by_latitude[1]:.2f}'
)
hour = {m: np.reshape(D['start'][m], (24, -1)).mean(1) for m in ('TiF-V', 'iTransformer')}
print(
    '[solar] starting hours with a higher error of TiF-V:',
    [
        (h, round(float(hour['TiF-V'][h] / hour['iTransformer'][h]), 3))
        for h in range(24)
        if hour['TiF-V'][h] > hour['iTransformer'][h]
    ],
)
widest = int(np.argmax(gap))
print(
    f'[solar] lower at {100 * np.mean(ours < host):.1f}% of {len(ours)} plants; '
    f'widest gap for a start at {hours[widest]:.2f} h, '
    f'{D["start"]["iTransformer"][widest]:.3f} against {D["start"]["TiF-V"][widest]:.3f}; '
    f'mse {D["mse"]}'
)

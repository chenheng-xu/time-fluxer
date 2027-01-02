"""Figure efficiency: training cost in single precision.

a: the mixing operation alone. b: whole models against the number of variables. c: error against
time on Traffic-CA. data.json comes from sources/efficiency/data.py.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import CAUSAL, CIRCULAR, GRID, MODELS, OURS, WIDTH, load, panel, plt, save

D = load(__file__)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../radar/data.json')) as f:
    MSE = {m: v['Traffic-CA']['96'] for m, v in json.load(f).items()}
MIXERS = {
    'attention_fused': (MODELS['iTransformer'][0], '^', 'Fused attention'),
    'fluxer_causal': (CAUSAL, 'D', 'Causal fluxer'),
    'fluxer': (CIRCULAR, 's', 'Circular fluxer'),
}
REAL = 7490  # variables of Traffic-CA, the largest dataset
# Model -> offset of its name from its point in panel c, in points, and alignment
SIDE = {
    'DLinear': (-2, -9, 'left'),
    'TSMixer': (6, 0, 'left'),
    'TimesNet': (6, 0, 'left'),
    'PatchTST': (0, -14, 'center'),
    'iTransformer': (4, 10, 'center'),
    'U-Cast': (7, 0, 'left'),
    'TiF-T': (-15, 12, 'center'),
    'TiF-V': (0, -12, 'center'),
    'TiF-S': (2, -12, 'center'),
    'TiF-P': (-8, 0, 'right'),
}


def short(value, _=None):
    """Tick label with k for thousands."""
    return f'{value / 1000:g}k' if value >= 1000 else f'{value:g}'


fig = plt.figure(figsize=(WIDTH, 2.15))
a, b, c = (
    fig.add_axes([left, 0.27, width, 0.67])
    for left, width in ((0.08, 0.205), (0.365, 0.205), (0.67, 0.325))
)

# a: sizes of the datasets filled, other sizes open
for arm, (color, marker, label) in MIXERS.items():
    points = [p for p in D['mixers'][arm]['powers'] if p[1]]
    a.plot(
        *zip(*points),
        color=color,
        marker=marker,
        ms=3.6,
        lw=1.5,
        mfc='white',
        mew=1,
        label=label,
        zorder=3,
    )
    for n, ms in D['mixers'][arm]['datasets']:
        if ms:
            real = n <= REAL + 4  # with the calendar tokens
            a.plot(
                n,
                ms,
                marker,
                color=color,
                mfc=color if real else 'white',
                mec='white' if real else color,
                mew=0.4 if real else 1,
                ms=4.8 if real else 3.6,
                zorder=5 if real else 4,
            )
fused, circular = (
    dict(map(tuple, D['mixers'][k]['powers'])) for k in ('attention_fused', 'fluxer')
)
print(
    '[efficiency] fused attention / circular fluxer:',
    {n: round(fused[n] / circular[n], 1) for n in fused if fused[n] and circular.get(n)},
)
fused, causal = (
    dict(map(tuple, D['mixers'][k]['powers'])) for k in ('attention_fused', 'fluxer_causal')
)
print(
    '[efficiency] fused attention / causal fluxer:',
    {n: round(fused[n] / causal[n], 1) for n in fused if fused[n] and causal.get(n)},
)
a.set_xlabel('Tokens $n$', labelpad=2)
a.set_ylabel('Mixing step (ms)', labelpad=2)

# b: sizes of the datasets filled, larger ones open
runs = D['models'] or {}
for m in ('iTransformer', 'TiF-P', 'TiF-V'):
    points = [(int(n), r['ms_per_sample']) for n, r in runs.get(m, {}).items() if r]
    if points:
        color, marker, _ = MODELS[m]
        b.plot(*zip(*points), color=color, lw=1.5, zorder=3)
        b.plot(
            *zip(*[p for p in points if p[0] <= REAL]),
            marker,
            color=color,
            ms=4.6,
            mec='white',
            mew=0.4,
            zorder=4,
        )
        b.plot(
            *zip(*[p for p in points if p[0] > REAL]),
            marker,
            color=color,
            mfc='white',
            mew=1,
            ms=4,
            zorder=4,
        )
        if any(r is None for r in runs[m].values()):
            b.plot(*points[-1], 'x', color=color, ms=7.5, mew=1.3, zorder=5)
        print(f'[efficiency] {m}:', {n: round(v, 1) for n, v in points})
b.axvspan(REAL * 1.13, 1.45e5, color='#EEF1F4', lw=0, zorder=0)
b.set_xlim(900, 1.3e5)
b.text(0.97, 0.04, 'Synthetic', transform=b.transAxes, ha='right', va='bottom', fontsize=8)
b.set_xlabel('Variables $C$', labelpad=2)
b.set_ylabel('Training (ms / sample)', labelpad=2)
for ax in (a, b):
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.minorticks_off()
    ax.set_xticks([1000, 10000, 100000])
    ax.xaxis.set_major_formatter(short)
    ax.yaxis.set_major_formatter(short)
    ax.grid(color=GRID, lw=0.7)
    ax.tick_params(pad=2)
a.set_yticks([1, 10, 100, 1000, 10000])
b.set_yticks([1, 10, 100, 1000, 10000])
b.set_ylim(0.5, 6e4)

def area(gib):
    """Area of the disc of a peak memory, large enough to surround the marker."""
    return 3.2 * gib + 40


# c: the disc around a marker grows with the peak memory
for m in reversed(MODELS):
    r = (runs.get(m) or {}).get(str(REAL))
    if not r or MSE[m] is None:
        continue
    color, marker, _ = MODELS[m]
    x = r['ms_per_sample']
    c.scatter(x, MSE[m], s=area(r['peak_gib']), color=color, alpha=0.28, lw=0, zorder=2)
    c.scatter(
        x, MSE[m], s=area(r['peak_gib']), facecolor='none', edgecolor=color, lw=0.8, zorder=2
    )
    c.plot(x, MSE[m], marker, color=color, ms=3.6, mew=0, zorder=4)
    dx, dy, side = SIDE[m]
    c.annotate(
        m,
        (x, MSE[m]),
        xytext=(dx, dy),
        textcoords='offset points',
        ha=side,
        va='center',
        fontsize=8,
        fontweight='bold' if m in OURS else 'normal',
        zorder=6,
    )
    print(
        f'[efficiency] {m} on Traffic-CA: {x:.2f} ms, {r["peak_gib"]:.1f} GiB, '
        f'{r["parts"]} parts, MSE {MSE[m]:.4f}'
    )
c.set_yscale('log')
c.minorticks_off()
c.set_xlim(-2, 47)
c.set_xticks(range(0, 41, 10))
c.set_ylim(0.045, 0.16)
c.set_yticks([0.05, 0.07, 0.1, 0.14])
c.yaxis.set_major_formatter('{x:.2f}')
c.grid(color=GRID, lw=0.7)
c.set_xlabel('Training (ms / sample)', labelpad=2)
c.set_ylabel('Test MSE', labelpad=2)
c.tick_params(pad=2)

# Panel letters and legends
for ax, letter in ((a, 'a'), (b, 'b'), (c, 'c')):
    panel(ax, letter, x=0, dx=-29, dy=0)
fig.legend(
    *a.get_legend_handles_labels(),
    ncol=3,
    loc='lower left',
    bbox_to_anchor=(0.0, -0.02),
    columnspacing=1.2,
    handletextpad=0.4,
    handlelength=1.5,
    labelspacing=0.25,
)
handles = [
    plt.Line2D(
        [],
        [],
        color=MODELS[m][0],
        marker=MODELS[m][1],
        lw=1.5,
        ms=4.6,
        mec='white',
        mew=0.4,
        label=m,
    )
    for m in ('iTransformer', 'TiF-P', 'TiF-V')
]
b.legend(
    handles=handles,
    loc='upper left',
    bbox_to_anchor=(-0.02, 1.03),
    fontsize=8,
    handletextpad=0.4,
    handlelength=1.3,
    labelspacing=0.15,
    borderpad=0.1,
)
bubbles = [
    plt.scatter([], [], s=area(g), fc='#E3E7EA', ec='#7D8E97', lw=0.8, label=f'{g} GiB')
    for g in (10, 40)
]
fig.legend(
    handles=bubbles,
    ncol=2,
    loc='lower right',
    bbox_to_anchor=(1.01, -0.02),
    columnspacing=1.2,
    handletextpad=0.4,
)
save(fig, __file__)

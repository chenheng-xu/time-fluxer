"""Figure varclosure: change of the test MSE of TiF-V when the circular axis is padded with zeros.

The models have no calendar tokens. a: one-sided padding. b: symmetric padding.
"""

import os
import sys

from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import DATASETS, ERROR, HORIZONS, WIDTH, cells, colorbar, load, name, plt, save

D, TITLES = load(__file__), dict(DATASETS)

# Closure -> change in percent [dataset, horizon], None where a run is missing
change = {
    c: [
        [
            None
            if None in (arms[c][str(h)], arms['circular'][str(h)])
            else 100 * (arms[c][str(h)] / arms['circular'][str(h)] - 1)
            for h in HORIZONS
        ]
        for arms in D.values()
    ]
    for c in ('causal', 'symmetric')
}
known = [v for rows in change.values() for row in rows for v in row if v is not None]
norm = TwoSlopeNorm(0, min(-5, min(known)), max(5, max(known)))
fig = plt.figure(figsize=(WIDTH, 1.42))
for left, closure, letter, title in (
    (0.115, 'causal', 'a', 'One-sided padding'),
    (0.57, 'symmetric', 'b', 'Symmetric padding'),
):
    ax = fig.add_axes([left, 0.385, 0.42, 0.36])
    cells(ax, change[closure], norm, ERROR, lambda v: f'{v:+.1f}'.replace('-', '\u2212'), size=8)
    ax.set_xticks([c + 0.5 for c in range(4)])
    ax.set_xticklabels([f'$H={h}$' for h in HORIZONS])
    ax.xaxis.tick_top()
    ax.set_yticks([r + 0.5 for r in range(len(D))])
    ax.set_yticklabels([TITLES[k] for k in D] if letter == 'a' else [], fontsize=9)
    name(ax, letter, title, dy=14)
    done = [v for row in change[closure] for v in row if v is not None]
    print(
        f'[varclosure] {closure}: higher in {sum(v > 0 for v in done)} of {len(done)}, '
        f'above 1% {sum(v > 1 for v in done)}, below -1% {sum(v < -1 for v in done)}, '
        f'range {min(done):.1f} to {max(done):.1f}'
    )
low, high = norm.vmin, norm.vmax
colorbar(
    fig,
    [0.44, 0.22, 0.42, 0.055],
    norm,
    ERROR,
    [t for t in (-20, -10, -5, 0, 5, 10, 20, 40, 60) if low <= t <= high],
    'Change of the MSE under padding (%)',
    'left',
)
save(fig, __file__)

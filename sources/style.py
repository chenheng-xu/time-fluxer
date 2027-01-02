"""Look shared by every figure of the paper: fonts, sizes, colors, and the parts that repeat."""

import glob
import json
import os

import matplotlib as mpl
import numpy as np

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Nimbus Sans as TrueType, which has the metrics of Helvetica.
FONTS = os.environ.get('TIF_FONTS', '/mnt/ddn/chenheng/tif/fonts')
for path in sorted(glob.glob(os.path.join(FONTS, 'NimbusSansTT-*.ttf'))):
    font_manager.fontManager.addfont(path)
FACE = 'Nimbus Sans TT'
font_manager.findfont(FACE, fallback_to_default=False)
mpl.rcParams.update(
    {
        'text.color': 'black',
        'axes.labelcolor': 'black',
        'axes.titlecolor': 'black',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'axes.edgecolor': 'black',
        'legend.labelcolor': 'black',
        'font.family': 'sans-serif',
        'font.sans-serif': [FACE],
        'font.size': 9,
        'axes.labelsize': 9,
        'axes.titlesize': 9,
        'legend.fontsize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'mathtext.fontset': 'custom',
        'mathtext.rm': FACE,
        'mathtext.it': FACE + ':italic',
        'mathtext.bf': FACE + ':bold',
        'mathtext.sf': FACE,
        'pdf.fonttype': 42,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'xtick.minor.size': 0,
        'ytick.minor.size': 0,
        'lines.linewidth': 1.4,
        'lines.markersize': 4.5,
        'legend.frameon': False,
        'legend.handlelength': 2.2,
        'axes.axisbelow': True,
    }
)

WIDTH = 5.5  # text width of the paper in inches
GRID = '#E9E9E6'
DATASETS = [
    ('AirQuality', 'Air Quality'),
    ('Atec', 'Atec'),
    ('Meter', 'Meter'),
    ('Temp', 'Temp'),
    ('Wind', 'Wind'),
    ('Traffic-CA', 'Traffic-CA'),
    ('Solar', 'Solar'),
]
HORIZONS = [12, 24, 48, 96]
OURS = ['TiF-P', 'TiF-V', 'TiF-S', 'TiF-T']

# Model -> color, marker, line style. Ours are drawn solid and filled, the baselines thin and open.
MODELS = {
    'TiF-P': ('#7952B3', 'o', '-'),
    'TiF-V': ('#5E9F45', 's', '-'),
    'TiF-S': ('#D9578F', 'h', '-'),
    'TiF-T': ('#2B83BA', 'D', '-'),
    'iTransformer': ('#DC8068', '^', '-'),
    'PatchTST': ('#C79535', 'v', '-'),
    'TSMixer': ('#258F8C', 'd', '-'),
    'TimesNet': ('#A65775', 'p', '-'),
    'U-Cast': ('#5284BC', 'X', '-'),
    'DLinear': ('#687585', 'P', '-'),
}
# Dataset -> color, and horizon -> marker.
DATA = {
    'AirQuality': '#6F9FB3',
    'Atec': '#BF8B1C',
    'Meter': '#8BAB73',
    'Temp': '#D98B5F',
    'Wind': '#B89BD2',
    'Traffic-CA': '#7D8E97',
    'Solar': '#7A58A6',
}
MARKS = dict(zip(HORIZONS, 'osD^'))

# The two closures, and the ways to forecast from a short history.
CAUSAL, CIRCULAR, OTHER = '#4F87A0', '#7F9F67', '#9AA5AB'
HISTORY = {
    'causal': dict(color=CAUSAL, marker='o', label='Causal'),
    'attention': dict(color='#5284BC', marker='s', label='Attention'),
    'circular': dict(color=CIRCULAR, marker='^', mfc='white', label='Circular'),
    'filled': dict(color=OTHER, marker='v', mfc='white', ls=':', label='Full window'),
}
# Color maps from low over even to high, for errors and for kernel weights.
ERROR = mpl.colors.LinearSegmentedColormap.from_list(
    'error', ['#3E7689', '#8FB6C4', '#D5E4E8', '#F7F7F4', '#F2DDC6', '#DDA873', '#BF6F2F']
)
WEIGHT = mpl.colors.LinearSegmentedColormap.from_list(
    'weight', ['#6BA5B3', '#CFE1E5', '#F7F7F4', '#D3C3E2', '#7E58A8']
)


def load(file):
    """The data.json next to the plot.py that calls this."""
    with open(os.path.join(os.path.dirname(os.path.abspath(file)), 'data.json')) as f:
        return json.load(f)


def panel(ax, letter, x=-0.02, y=1.0, dx=-20, dy=4):
    """Bold panel letter at a corner of the axes, moved by (dx, dy) points."""
    ax.annotate(
        letter,
        (x, y),
        xycoords='axes fraction',
        xytext=(dx, dy),
        textcoords='offset points',
        fontsize=9,
        fontweight='bold',
        ha='left',
        va='bottom',
    )


def name(ax, letter, title, x=0, dx=0, dy=4):
    """Panel letter and what the panel shows, in one line above the axes."""
    ax.annotate(
        letter,
        (x, 1),
        xycoords='axes fraction',
        xytext=(dx, dy),
        textcoords='offset points',
        fontsize=9,
        fontweight='bold',
        va='bottom',
    )
    ax.annotate(
        title,
        (x, 1),
        xycoords='axes fraction',
        xytext=(dx + 9, dy),
        textcoords='offset points',
        fontsize=9,
        va='bottom',
    )


def line(model, **changes):
    """Line style of a model for plot(), with `changes`."""
    color, marker, style = MODELS[model]
    ours = model in OURS
    look = dict(
        color=color,
        marker=marker,
        ls=style,
        lw=1.7 if ours else 1.1,
        ms=4.6 if ours else 4,
        mew=0.9,
        mfc=color if ours else 'white',
        mec=color,
        zorder=4 if ours else 3,
        label=model,
    )
    return {**look, **changes}


def cells(ax, values, norm, cmap, text, size=7, missing='\u2013', rotate=0):
    """A heat map with its numbers in the cells; None or nan is a cell without data."""
    values = np.array([[np.nan if v is None else v for v in row] for row in values], float)
    rows, columns = values.shape
    ax.pcolormesh(
        np.arange(columns + 1),
        np.arange(rows + 1),
        np.ma.masked_invalid(values),
        cmap=cmap,
        norm=norm,
        edgecolors='white',
        lw=1,
    )
    for (r, c), v in np.ndenumerate(values):
        dark = np.isfinite(v) and np.dot(cmap(norm(v))[:3], (0.299, 0.587, 0.114)) < 0.5
        ax.text(
            c + 0.5,
            r + 0.52,
            text(v) if np.isfinite(v) else missing,
            ha='center',
            va='center',
            fontsize=size,
            rotation=rotate,
            color='white' if dark else 'black',
        )
    ax.set_xlim(0, columns)
    ax.set_ylim(rows, 0)
    ax.tick_params(length=0, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def even(center, values, least=0):
    """A linear norm that reaches equally far to both sides of `center`."""
    reach = max([abs(v - center) for v in values] + [least])
    return mpl.colors.Normalize(center - reach, center + reach)


def colorbar(fig, box, norm, cmap, ticks, label, side='bottom'):
    """A horizontal color bar in `box`, with its label below or to the left."""
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm, cmap), cax=fig.add_axes(box), orientation='horizontal'
    )
    bar.set_ticks(ticks)
    bar.set_ticklabels([f'{t:g}'.replace('-', '\u2212') for t in ticks])
    bar.ax.minorticks_off()
    bar.outline.set_linewidth(0.5)
    bar.ax.tick_params(length=2, pad=1.5)
    if side == 'left':
        bar.ax.text(
            -0.03, 0.5, label, transform=bar.ax.transAxes, ha='right', va='center', fontsize=9
        )
    else:
        bar.set_label(label, labelpad=1)
    return bar


def save(fig, file):
    """Write <folder>.pdf, and a png to look at, into the folder TIF_FIGURES."""
    out, name = os.environ['TIF_FIGURES'], os.path.basename(os.path.dirname(os.path.abspath(file)))
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, f'{name}.pdf'), dpi=600)
    fig.savefig(os.path.join(out, f'{name}.png'), dpi=220)
    plt.close(fig)
    print(f'[figure] {name}', flush=True)


def taps(shares, circular):
    """Offsets in patches and the weight over that of a flat kernel, mean over the layers.

    The later half of a ring has negative offsets.
    """
    share = np.mean(shares, 0)
    n = len(share)
    offset = np.arange(n)
    if circular:
        offset = np.where(offset > n // 2, offset - n, offset)
    order = np.argsort(offset)
    return offset[order], share[order] * n

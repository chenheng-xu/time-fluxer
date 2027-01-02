"""Figure overview: the model, the two closures, the four variants, a fluxer layer, and the fluxer.

Drawn in points at the width of the text, no data.
"""

import math
import os
import sys

from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import plt, save

WIDTH, HEIGHT = 396, 276
EDGE = '#48545C'
TIME, VARIABLE, MIXER = '#C8E1EC', '#D4E6B9', '#D9C4E8'
NORM, EMBED, LINEAR, ACTIVATION, OTHER = '#CFE4EE', '#DDEADC', '#F7DFC5', '#E6D8EF', '#ECEEEF'
TITLE = '#E7C3CB'
LOWER = ['#54889C', '#7DAABD', '#9FC2D0', '#C0D8E2', '#DCEAF0']  # of the Toeplitz matrix
RING = ['#8BAB73', '#AAC195', '#CADBB9', '#DCE8D0', '#EFF5E8']  # of the circulant
SERIES = ['#2A9D8F', '#A85BA8', '#C98F1B']

fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, WIDTH)
ax.set_ylim(HEIGHT, 0)
ax.axis('off')


def text(x, y, content, **style):
    """Text with its baseline at y."""
    ax.text(
        x, y, content, **{'ha': 'center', 'va': 'baseline', 'fontsize': 8, 'zorder': 6, **style}
    )


def panel(x, y, w, h, color, letter=''):
    """The background of a panel and its letter."""
    shape = 'round,pad=0,rounding_size=3.2'
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=shape, fc=color, ec='none', zorder=0))
    text(x + 4, y + 10.5, letter, ha='left', fontsize=9, fontweight='bold')


def box(x, y, w, h, color, label='', turn=False, **style):
    """A rounded box around its label."""
    shape = 'round,pad=0,rounding_size=2'
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle=shape, fc=color, ec=EDGE, lw=0.8, zorder=3)
    )
    look = {'va': 'center_baseline' if not turn else 'center', 'linespacing': 1.1, **style}
    text(x + w / 2, y + h / 2, label, rotation=90 if turn else 0, **look)


def title(x, y, w, color, label):
    """The name of a panel on a colored strip."""
    shape = 'round,pad=0,rounding_size=1.8'
    ax.add_patch(FancyBboxPatch((x, y), w, 13, boxstyle=shape, fc=color, ec='none', zorder=1))
    text(x + w / 2, y + 9.5, label)


def line(*points, tip=True, dash=None):
    """A line through the points, with an arrowhead at the last one."""
    (x0, y0), (x1, y1) = points[-2:]
    angle = math.atan2(y1 - y0, x1 - x0)
    c, s = math.cos(angle), math.sin(angle)
    if tip:
        corners = [
            (x1, y1),
            (x1 - 4 * c + 1.8 * s, y1 - 4 * s - 1.8 * c),
            (x1 - 4 * c - 1.8 * s, y1 - 4 * s + 1.8 * c),
        ]
        ax.add_patch(Polygon(corners, fc=EDGE, ec='none', zorder=4))
        points = [*points[:-1], (x1 - 3 * c, y1 - 3 * s)]
    path = Path(points, [Path.MOVETO] + [Path.LINETO] * (len(points) - 1))
    style = (0, dash) if dash else '-'
    ax.add_patch(
        PathPatch(path, fc='none', ec=EDGE, lw=0.8, ls=style, joinstyle='round', zorder=2)
    )


def operator(x, y, sign, color='white'):
    """A sum or an elementwise product."""
    ax.add_patch(Circle((x, y), 3.6, fc=color, ec=EDGE, lw=0.8, zorder=4))
    if sign == '+':
        for dx, dy in ((2, 0), (0, 2)):
            ax.plot([x - dx, x + dx], [y - dy, y + dy], color=EDGE, lw=0.8, zorder=5)
    else:
        ax.add_patch(Circle((x, y), 0.9, fc=EDGE, ec='none', zorder=5))


def matrix(x, y, colors, wrap, size=5.6):
    """The matrix of a mixer over five tokens: entry (t, s) has the color of t - s."""
    n = len(colors)
    for t in range(n):
        for s in range(n):
            shown = s <= t or wrap
            ax.add_patch(
                Rectangle(
                    (x + s * size, y + t * size),
                    size,
                    size,
                    fc=colors[(t - s) % n] if shown else 'white',
                    ec=EDGE,
                    lw=0.35,
                    zorder=3,
                )
            )


def tokens(x, y, labels, width, color):
    """A row of tokens."""
    for i, label in enumerate(labels):
        face = OTHER if label == 'cal.' else color
        ax.add_patch(
            Rectangle((x + i * width, y), width, 14, fc=face, ec=EDGE, lw=0.8, zorder=3)
        )
        text(x + (i + 0.5) * width, y + 9.7, label)


# a: the whole model
panel(0, 0, WIDTH, 57, '#FBE8DB', 'a')
for left, name, size, mark in ((25, 'x', 'X', 'L'), (355, r'\hat{y}', r'\hat{Y}', 'H')):
    for row, (index, color) in enumerate(zip('12C', SERIES)):
        y = (19, 28, 42)[row]
        text(left - 3, y + 2, f'${name}_{{{index}}}$', ha='right')
        x = [left + 0.5 * i for i in range(75)]
        phase = 2.1 * row + left
        ax.plot(
            x,
            [y + 1.5 * math.sin(0.33 * v + phase) + 0.8 * math.sin(0.81 * v + phase) for v in x],
            color=color,
            lw=1.1,
            zorder=3,
        )
    for dot in (-2.2, 0, 2.2):
        ax.add_patch(Circle((left + 18.5, 35 + dot), 0.55, fc='black', ec='none', zorder=3))
    text(left + 18.5, 10.5, rf'${size}$: $C\times {mark}$')
text(205, 10.5, r'$Z$: $C\times N\times D$')
blocks = [
    (74, 37, NORM, 'Instance\nNorm'),
    (121, 46, EMBED, 'Patch\nEmbedding'),
    (177, 56, MIXER, ''),
    (243, 42, LINEAR, 'Projection\nLayer'),
    (295, 37, NORM, 'Instance\nDenorm'),
]
for x, w, color, label in blocks:
    box(x, 16, w, 27, color, label, va='center')
text(205, 27.5, 'TiF Encoder', fontweight='bold')
text(205, 38, 'T / V / S / P')
ends = [64] + [x + w for x, w, *_ in blocks]
for start, end in zip(ends, [x for x, *_ in blocks] + [342]):
    line((start, 29.5), (end, 29.5))
line((92.5, 43), (92.5, 51), (313.5, 51), (313.5, 43), dash=(2.4, 1.6))
ax.add_patch(Rectangle((192, 47), 26, 8, fc='#FBE8DB', ec='none', zorder=3))
text(205, 53.5, r'$\mu$, $\sigma$')

# b: the two closures
for top, color, strip, label, rule, name, cells, colors, shape in (
    (
        62,
        '#EAF3FA',
        TIME,
        'Temporal mixing (T)',
        'Causal: pad to $2N$, keep $N$',
        r'$x_\mathrm{t}$',
        ['$p_1$', '$p_2$', '$\\cdots$', '$p_N$'],
        LOWER,
        'Toeplitz',
    ),
    (
        127,
        '#EDF5E6',
        VARIABLE,
        'Variable mixing (V)',
        'Circular: no padding',
        r'$x_\mathrm{v}$',
        ['$v_1$', '$v_2$', '$\\cdots$', '$v_C$', 'cal.'],
        RING,
        'Circulant',
    ),
):
    panel(0, top, 172, 60, color, 'b' if top == 62 else '')
    title(15, top + 3.5, 82, strip, label)
    text(6, top + 29, rule, ha='left')
    text(6, top + 48, name, ha='left')
    tokens(18, top + 38, cells, 108 / len(cells), strip)
    line((126, top + 45), (139, top + 45))
    matrix(139, top + 25, colors, colors is RING)
    text(153, top + 19, shape)

# c: the four variants
for x, top, name, label, layers in (
    (177, 62, 'TiF-T', 'Temporal only', r'$\ell_\mathrm{T}$ layers'),
    (289, 62, 'TiF-V', 'Variable only', r'$\ell_\mathrm{V}$ layers'),
    (177, 127, 'TiF-S', 'Serial wiring', r'$\ell_\mathrm{T}+\ell_\mathrm{V}$ layers'),
    (289, 127, 'TiF-P', 'Parallel wiring', r'$\ell_\mathrm{T}+\ell_\mathrm{V}$ layers'),
):
    panel(x, top, 107, 60, '#F0EAF6', 'c' if name == 'TiF-T' else '')
    title(x + 13, top + 3.5, 30, MIXER, name)
    text(x + 48, top + 13, label, ha='left')
    text(x + 53.5, top + 56, layers)
    text(x + 9, top + 36, '$x$')
    y = top + 33.5
    if name in ('TiF-T', 'TiF-V'):
        line((x + 15, y), (x + 41, y))
        box(x + 41, y - 7, 25, 14, *((TIME, 'T') if name == 'TiF-T' else (VARIABLE, 'V')))
        line((x + 66, y), (x + 95, y))
    elif name == 'TiF-S':
        line((x + 15, y), (x + 27, y))
        box(x + 27, y - 7, 22, 14, TIME, 'T')
        line((x + 49, y), (x + 61, y))
        box(x + 61, y - 7, 22, 14, VARIABLE, 'V')
        line((x + 83, y), (x + 95, y))
    else:
        for dy, color, axis in ((-6.8, TIME, 'T'), (6.8, VARIABLE, 'V')):
            line((x + 15, y), (x + 24, y), (x + 24, y + dy), (x + 36, y + dy))
            box(x + 36, y + dy - 5.6, 22, 11.2, color, axis)
            line((x + 58, y + dy), (x + 75, y + dy), (x + 75, y), tip=False)
        ax.add_patch(Circle((x + 75, y), 5.4, fc='white', ec=EDGE, lw=0.8, zorder=4))
        text(x + 75, y + 2, r'$\gamma$')
        line((x + 80.4, y), (x + 95, y))

# d: a fluxer layer
TOP = 192
panel(0, TOP, 172, 84, '#F4F4EF', 'd')
title(15, TOP + 3.5, 50, TITLE, 'Fluxer layer')
text(70, TOP + 13, 'FFN: Linear, GELU, Linear', ha='left')
y = TOP + 46
text(6, y + 2.5, '$x$')
blocks = [(25, MIXER, 'Fluxer'), (66, EMBED, 'LayerNorm'), (97, MIXER, 'FFN')]
blocks.append((138, EMBED, 'LayerNorm'))
for x, color, label in blocks:
    box(x, y - 24, 15, 48, color, label, turn=True)
gaps = [(11, 25), (40, 49.4), (56.6, 66), (81, 97), (112, 121.4), (128.6, 138), (153, 167)]
for start, end in gaps:
    line((start, y), (end, y))
for start, plus in ((18, 53), (89, 125)):
    ax.add_patch(Circle((start, y), 1, fc=EDGE, ec='none', zorder=4))
    line((start, y), (start, y + 31), (plus, y + 31), (plus, y + 3.6))
    operator(plus, y, '+')

# e: the fluxer
panel(177, TOP, 219, 84, '#F4F4EF', 'e')
title(190, TOP + 3.5, 32, TITLE, 'Fluxer')
operator(233, TOP + 10.2, '*')
text(239, TOP + 13, 'Elementwise product', ha='left')
text(389, TOP + 13, r'$\mathbf{B}$: static kernel', ha='right')
U, C, Z = TOP + 31, TOP + 50, TOP + 72
text(183, C + 2.5, '$x$')
line((187.5, C), (195, C))
box(195, TOP + 22, 14, 56, LINEAR, 'Linear', turn=True)
line((209, C), (216, C))
box(216, TOP + 22, 14, 56, ACTIVATION, 'SiLU', turn=True)
for y, name in ((U, 'u'), (C, 'c'), (Z, 'z')):
    text(236, y - 2.5, rf'$\mathbf{{{name}}}$')
line((230, U), (263, U))
line((230, C), (245.4, C))
operator(249, C, '+')
text(249, C + 15.5, r'$\mathbf{B}$')
line((249, C + 9), (249, C + 3.6))
line((252.6, C), (263, C))
for y in (U, C):
    box(263, y - 6.5, 20, 13, NORM, 'FFT')
M = (U + C) / 2
line((283, U), (292, U), (292, M - 3.6))
line((283, C), (292, C), (292, M + 3.6))
operator(292, M, '*')
line((295.6, M), (302, M))
box(302, M - 6.5, 22, 13, NORM, 'IFFT')
text(330, M - 2.5, r'$\mathbf{y}$')
line((324, M), (336.4, M))
operator(340, M, '*', '#F8D99F')
line((230, Z), (340, Z), (340, M + 3.6))
line((343.6, M), (350, M))
box(350, M - 23, 14, 46, EMBED, 'LayerNorm', turn=True)
line((364, M), (370, M))
box(370, M - 15, 14, 30, LINEAR, 'Linear', turn=True)
line((384, M), (393, M))
save(fig, __file__)

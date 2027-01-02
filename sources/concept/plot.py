"""Figure concept: what one token reads along time and across variables, under the two closures.

a: along time the dark patch reads the past, and the wrap from the last patch to the first is cut.
b: across variables the wrap stays, which closes the axis into a ring. Drawn in points, no data.
"""

import math
import os
import sys

from matplotlib.patches import Arc, Circle, FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import plt, save

TIME, TIME_LIGHT = '#4F87A0', '#CFE2EC'
RING, RING_LIGHT = '#6F9455', '#D7E7C3'
WRAP, LATER, LATER_LIGHT = '#CB6A33', '#C4CACE', '#F4F5F6'
WIDTH, HEIGHT = 198, 118
STROKE = 1.3  # line width of every arrow

fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, WIDTH)
ax.set_ylim(HEIGHT, 0)
ax.axis('off')


def line(points, color, width, dash=None, z=2):
    """A straight line through 2 points or a cubic curve with 4 control points."""
    codes = [Path.MOVETO] + [Path.LINETO if len(points) == 2 else Path.CURVE4] * (len(points) - 1)
    style = (0, dash) if dash else '-'
    ax.add_patch(
        PathPatch(
            Path(points, codes), fc='none', ec=color, lw=width, ls=style, capstyle='round', zorder=z
        )
    )


def head(tip, angle, color, length=4.8, half=2.3):
    """An arrowhead that points along `angle`."""
    (x, y), c, s = tip, math.cos(angle), math.sin(angle)
    back = x - length * c, y - length * s
    corners = [
        tip,
        (back[0] + half * s, back[1] - half * c),
        (back[0] - half * s, back[1] + half * c),
    ]
    ax.add_patch(Polygon(corners, fc=color, ec='none', zorder=3))


def text(x, y, content, **style):
    """Text with its baseline at y."""
    ax.text(
        x, y, content, **{'ha': 'center', 'va': 'baseline', 'fontsize': 9, 'zorder': 6, **style}
    )


def loop(x, y, angle, color):
    """An arrow from a token to itself, which leaves it at (x, y) along `angle`."""
    c, s = math.cos(angle), math.sin(angle)

    def at(out, side):
        return x + out * c - side * s, y + out * s + side * c

    line([at(0.8, 3.2), at(13, 8), at(13, -8), at(3.6, -3.6)], color, STROKE)
    tip, back = at(0.9, -3.2), at(5, -4)
    head(tip, math.atan2(tip[1] - back[1], tip[0] - back[0]), color, 4.4, 2.1)


# a: six patches, the fourth reads itself and the three before it
count, focus, wide, tall, top = 6, 3, 12.5, 15, 50
center = [4 + i * (wide + 4.3) + wide / 2 for i in range(count)]
bottom, middle = top + tall, (center[0] + center[-1]) / 2
for i in range(focus):
    x, end, height = center[i], center[focus], top - 9 - 11 * (focus - i)
    line([(x, top - 1.5), (x, height), (end, height), (end, top - 4.5)], TIME, STROKE)
head((center[focus], top - 1), math.pi / 2, TIME, 5.5, 2.9)
loop(center[focus], top + tall, math.pi / 2, TIME)
for i, x in enumerate(center):
    face, edge = (TIME_LIGHT, TIME) if i < focus else (LATER_LIGHT, LATER)
    ax.add_patch(
        FancyBboxPatch(
            (x - wide / 2, top),
            wide,
            tall,
            boxstyle='round,pad=0,rounding_size=2.4',
            fc=TIME if i == focus else face,
            ec=TIME if i == focus else edge,
            lw=0.9,
            zorder=4,
        )
    )
text(center[0], top + 10.4, '1', fontsize=8)
text(center[-1], top + 10.4, '$N$', fontsize=8)
first, last = center[0], center[-1]
line(
    [(last, bottom + 2), (last, bottom + 25), (first, bottom + 25), (first, bottom + 6)],
    WRAP,
    STROKE,
    (2.3, 2),
)
head((first, bottom + 1.6), -math.pi / 2, WRAP, 5.2, 2.6)
y = bottom + 19.5
ax.add_patch(Circle((middle, y), 6, fc='white', ec='none', zorder=2.5))
for sign in (1, -1):
    line([(middle - 3.2, y - 3.2 * sign), (middle + 3.2, y + 3.2 * sign)], WRAP, 1.9, z=3)
line([(4, 101), (last + wide / 2 - 3, 101)], 'black', 0.8)
head((last + wide / 2 + 1, 101), 0, 'black', 5, 2.4)
text(middle, 113, 'Time')

# b: eight variables on a ring, one of them reads itself and all the others
count, focus, x0, y0, radius, node = 8, 4, 152, 59, 32, 6.3
angles = [2 * math.pi * (k + 0.5) / count for k in range(count)]


def polar(angle, r):
    """Point at a clockwise angle from the top of the ring."""
    return x0 + r * math.sin(angle), y0 - r * math.cos(angle)


spots = [polar(a, radius) for a in angles]
gap = math.degrees(angles[0])
ax.add_patch(
    Arc((x0, y0), 2 * radius, 2 * radius, theta1=gap - 90, theta2=270 - gap, ec='#B7C9AA', lw=0.9)
)
for k, (x, y) in enumerate(spots):
    if k != focus:
        dx, dy = spots[focus][0] - x, spots[focus][1] - y
        angle, far = math.atan2(dy, dx), math.hypot(dx, dy) - node - 1.2
        c, s = math.cos(angle), math.sin(angle)
        line([(x, y), (x + (far - 2.5) * c, y + (far - 2.5) * s)], RING, STROKE)
        head((x + far * c, y + far * s), angle, RING, 3.9, 1.65)
    ax.add_patch(
        Circle((x, y), node, fc=RING if k == focus else RING_LIGHT, ec=RING, lw=0.9, zorder=4)
    )
x, y = polar(angles[focus], radius + node)
loop(x, y, math.atan2(y - y0, x - x0), RING)
text(spots[0][0], spots[0][1] + 2.9, '1', fontsize=8)
text(spots[-1][0], spots[-1][1] + 2.9, '$C$', fontsize=8)
start, tip = polar(-angles[0], radius + node + 1.4), polar(angles[0], radius + node + 1.2)
bend = [polar(sign * angles[0] * 0.8, radius + node + 13) for sign in (-1, 1)]
angle = math.atan2(tip[1] - bend[1][1], tip[0] - bend[1][0])
line([start, *bend, (tip[0] - 3 * math.cos(angle), tip[1] - 3 * math.sin(angle))], WRAP, STROKE)
head(tip, angle, WRAP, 5.2, 2.6)
text(x0, 113, 'Variables')

for x, letter in ((0, 'a'), (110, 'b')):
    text(x, 9, letter, ha='left', fontweight='bold')
save(fig, __file__)

"""Print how close neighbors in the stored order of the variables are.

    python sources/datasets/order.py <folder of Time-HD> [<sensor metadata of LargeST>]

Solar names the coordinates of a plant in its column. Traffic-CA names the sensors, and the metadata
of LargeST (a csv with the columns ID, Lat and Lng) locates them. Air Quality names a city and an
indicator.
"""

import csv
import os
import re
import sys

import numpy as np

RADIUS = 6371.0  # of the earth, in km


def columns(folder, file):
    """Names of the variables of a dataset, in the stored order."""
    with open(os.path.join(folder, file), newline='') as f:
        return [c for c in next(csv.reader(f)) if c.strip() not in ('', 'date')]


def distance(a, b):
    """Distances in km between points [..., 2], given as latitude and longitude in degrees."""
    a, b = np.radians(a), np.radians(b)
    h = (
        np.sin((b[..., 0] - a[..., 0]) / 2) ** 2
        + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin((b[..., 1] - a[..., 1]) / 2) ** 2
    )
    return 2 * RADIUS * np.arcsin(np.sqrt(h))


def describe(name, points):
    """Print the distances between neighbors and between all pairs."""
    points = np.array(points)
    near = distance(points[:-1], points[1:])
    pairs = np.concatenate([distance(p, points[i + 1 :]) for i, p in enumerate(points)])
    print(
        f'[order] {name}: {len(points)} variables, neighbors {np.median(near):.1f} km apart at '
        f'the median and {100 * (near <= 5).mean():.0f}% of them at most 5 km, all pairs '
        f'{np.median(pairs):.0f} km'
    )


def main():
    """Describe the order of the three datasets whose columns carry a meaning."""
    folder = sys.argv[1]
    if len(sys.argv) > 2:
        with open(sys.argv[2], newline='') as f:
            place = {row['ID']: (float(row['Lat']), float(row['Lng'])) for row in csv.DictReader(f)}
        describe('Traffic-CA', [place[c] for c in columns(folder, 'largest_ca.csv')])
    plants = [
        re.match(r'Actual_(-?[\d.]+)_(-?[\d.]+)_', c).groups()
        for c in columns(folder, 'nrel_solar_power.csv')
    ]
    describe('Solar', [(float(lat), float(lon)) for lat, lon in plants])
    cities = [c.rsplit('_', 1)[0] for c in columns(folder, 'china_air_quality.csv')]
    same = sum(a == b for a, b in zip(cities, cities[1:])) / (len(cities) - 1)
    print(
        f'[order] Air Quality: {100 * same:.0f}% of the neighbors measure the same city, '
        f'one of {len(set(cities))}'
    )


if __name__ == '__main__':
    main()

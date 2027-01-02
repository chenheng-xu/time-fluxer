"""Print where TiF-V gains over iTransformer on Solar, from the data.json of the figure.

    python sources/solar/regions.py
"""

import json
import os

import numpy as np

# Region -> southern, northern, western and eastern edge in degrees
REGIONS = {
    'Southern California and Arizona': (31.3, 36, -121, -109.05),
    'northern Great Plains': (40, 49, -112, -96),
}


def main():
    """Print the ratios over all plants and per region."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data.json')) as f:
        data = json.load(f)
    lat, lon = np.array(data['lat']), np.array(data['lon'])
    ours, host = (np.array(data['variable'][m]) for m in ('TiF-V', 'iTransformer'))
    behind = ours > host
    print(f'TiF-V is lower at {100 * np.mean(ours < host):.1f}% of {len(ours)} plants')
    low, median, high = np.percentile(host / ours, [5, 50, 95])
    print(f'iTransformer / TiF-V: median {median:.2f}, 5% to 95% of plants {low:.2f} to {high:.2f}')
    for name, (south, north, west, east) in REGIONS.items():
        here = (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
        print(
            f'{name}: {here.sum()} plants, median of TiF-V / iTransformer '
            f'{np.median(ours[here] / host[here]):.2f}, '
            f'{(here & behind).sum()} of the {behind.sum()} plants where iTransformer is ahead'
        )


if __name__ == '__main__':
    main()

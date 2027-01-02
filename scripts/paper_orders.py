"""Test error of trained models when the variables of the test set are reordered.

    python scripts/paper_orders.py probe/orders_*.json

Input: the files of `python -m experiments.probe orders`. Prints one row per run: the test MSE in
the order of training, the range over the random orders, and the change in percent.
"""

import json
import sys

for path in sys.argv[1:]:
    with open(path) as f:
        result = json.load(f)
    mse = {order: value['mse'] for order, value in result['values'].items()}
    first = mse['original']
    low, high = (pick(v for k, v in mse.items() if k.startswith('random')) for pick in (min, max))
    print(
        f'{result["run"]}: {first:.3f} & {low:.3f} to {high:.3f} & '
        f'{100 * (low / first - 1):+.0f} to {100 * (high / first - 1):+.0f} \\\\'
    )

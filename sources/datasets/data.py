"""Write data.json of the datasets figure from the statistics of the training parts.

    python sources/datasets/data.py <folder with one npz per dataset>

Each npz holds `evals`, `corr_hist`, `corr_edges`, `acf_q` and `meta`.
"""

import json
import os
import sys

import numpy as np

out = {}
for file in sorted(os.listdir(sys.argv[1])):
    z = np.load(os.path.join(sys.argv[1], file), allow_pickle=True)
    share = np.cumsum(z['evals']) / z['evals'].sum()
    at = np.unique(
        np.r_[
            np.round(np.geomspace(1, len(share), 160)).astype(int), np.searchsorted(share, 0.9) + 1
        ]
    )
    width = np.diff(z['corr_edges'])
    out[file[:-4]] = {
        'C': json.loads(str(z['meta']))['C'],
        'cumulative': [[int(k), round(float(share[k - 1]), 5)] for k in at],
        'density': [round(float(v), 4) for v in z['corr_hist'] / z['corr_hist'].sum() / width],
        'acf': [round(float(v), 4) for v in z['acf_q'][1][:96]],
    }
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data.json'), 'w') as f:
    json.dump(out, f)
print({k: v['C'] for k, v in out.items()})

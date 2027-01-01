"""Write data.json of the efficiency figure and print the numbers of the text.

    python sources/efficiency/data.py <folder of the timings>

The folder holds the files of `experiments.timing` and `experiments.mixers`. Files with `bf16` in
their name are the measurements under autocast.
"""

import glob
import json
import os
import sys


def read(folder, bf16):
    """Mixer and model timings of one precision."""
    mixers, models = {}, {}
    for path in sorted(glob.glob(os.path.join(folder, '*.json'))):
        with open(path) as f:
            content = json.load(f)
        if 'runs' not in content or ('bf16' in os.path.basename(path)) != bf16:
            continue
        if 'operation' not in content:
            for model, runs in content['runs'].items():
                models.setdefault(model, {}).update(runs)
            continue
        runs = content['runs']
        mixers[content['operation']] = {
            'powers': [[r['n'], r['ms']] for name, r in runs.items() if name.startswith('2^')],
            'smooth': [[r['n'], r['ms']] for name, r in runs.items() if 'smooth' in name],
            'datasets': [
                [r['n'], r['ms']]
                for name, r in runs.items()
                if not name.startswith('2^') and 'smooth' not in name
            ],
        }
    models = {m: dict(sorted(runs.items(), key=lambda x: int(x[0]))) for m, runs in models.items()}
    return {'mixers': mixers, 'models': models}


def ratios(above, below):
    """Size -> quotient of two lists of [size, time]."""
    below = dict(map(tuple, below))
    return {n: round(t / below[n], 2) for n, t in above if t and below.get(n)}


def times(runs):
    """[variables, milliseconds per sample] of a model."""
    return [[int(n), r and r['ms_per_sample']] for n, r in runs.items()]


data = read(sys.argv[1], False)
data['bf16'] = read(sys.argv[1], True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data.json'), 'w') as f:
    json.dump(data, f, indent=1)

mixers, models = data['mixers'], data['models']
for group in ('powers', 'smooth', 'datasets'):
    ring = mixers['fluxer'][group]
    print(f'{group}: fused / ring', ratios(mixers['attention_fused'][group], ring))
    print(f'{group}: causal / ring', ratios(mixers['fluxer_causal'][group], ring))
    if 'attention_fused' in data['bf16']['mixers']:
        fused = data['bf16']['mixers']['attention_fused'][group]
        print(f'{group}: fused in bf16 / ring', ratios(fused, ring))
pairs = zip(mixers['fluxer']['datasets'], mixers['fluxer']['smooth'])
print('ring at a dataset / smooth:', {a[0]: round(a[1] / b[1], 2) for a, b in pairs})
for name, runs in (('single', models), ('bf16', data['bf16']['models'])):
    both = [times(runs.get(m, {})) for m in ('iTransformer', 'TiF-V')]
    print(f'{name}: iTransformer / TiF-V', ratios(*both))
    for m in runs:
        print(f'{name}: {m}, ms per sample', {n: t and round(t, 2) for n, t in times(runs[m])})

"""Train and test one model on one dataset and horizon.

    python main.py --model TiF-V --dataset Solar --pred_len 96
    python main.py --model TiF-V --dataset Solar --pred_len 96 static_kernel=explicit lr=0.0005
    torchrun --standalone --nproc_per_node=2 main.py --model TiF-V --dataset Solar --pred_len 96

`key=value` overrides any key of configs/train.yaml and configs/<model>.yaml. With torchrun the same
run uses several GPUs.
"""

import argparse
import os
import sys
from types import SimpleNamespace

import yaml

from dataset.timehd import DATASETS
from experiments.runner import Diverged, run
from models import MODELS

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs')


def load_yaml(name):
    """The config file `name` as a dict."""
    with open(os.path.join(CONFIGS, f'{name}.yaml')) as f:
        return yaml.safe_load(f)


def parse_like(text, default):
    """Read an override with the type of the value it replaces."""
    if isinstance(default, bool):
        return {'true': True, 'false': False}[text.lower()]
    return type(default)(text)


def load_config(model, dataset, pred_len, seed=None, overrides=(), accum_steps=1):
    """The config of a run and its name.

    Merges configs/train.yaml, configs/<model>.yaml and the key=value overrides. The name lists the
    overrides in alphabetical order.
    """
    shared, own = load_yaml('train'), load_yaml(model)
    if set(shared) & set(own):
        raise ValueError(f'{model}.yaml redefines shared keys: {sorted(set(shared) & set(own))}')
    cfg = {'model': model, 'dataset': dataset, 'pred_len': pred_len, **shared, **own}
    cfg['accum_steps'] = accum_steps
    cfg['seed'] = cfg['seed'] if seed is None else seed
    changed = []
    if len({item.partition('=')[0] for item in overrides}) < len(overrides):
        raise ValueError(f'a key is set twice: {" ".join(overrides)}')
    for item in sorted(overrides):
        key, _, value = item.partition('=')
        if key not in {**shared, **own} or key == 'seed':
            raise KeyError(f'{key} is not a config key of {model}')
        cfg[key] = parse_like(value, cfg[key])
        changed.append(f'{key}={cfg[key]}')
    name = '_'.join(
        [model, dataset, f'L{cfg["seq_len"]}', f'H{pred_len}', f's{cfg["seed"]}', *changed]
    )
    return SimpleNamespace(**cfg), name


def parse_args(argv=None):
    """Command line of a run; `argv` replaces that of this process."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--pred_len', required=True, type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--accum_steps', type=int, default=1)
    parser.add_argument('--out_dir', default='./runs')
    parser.add_argument('overrides', nargs='*', metavar='key=value')
    return parser.parse_args(argv)


def config_from(args):
    """`load_config` for parsed arguments."""
    return load_config(
        args.model, args.dataset, args.pred_len, args.seed, args.overrides, args.accum_steps
    )


if __name__ == '__main__':
    arguments = parse_args()
    try:
        run(*config_from(arguments), arguments.out_dir)
    except Diverged as error:
        print(f'Diverged in the first epoch: {error}', flush=True)
        sys.exit(Diverged.EXIT_CODE)

"""Measurements on finished runs for the figures of the paper.

    python -m experiments.probe <measurement> <folder with the runs> <out folder> <run> [<run> ...]

Writes <out folder>/<measurement>_<run>.json. Each measurement first reproduces the test MSE in the
record of the run.

    contexts   Test MSE when only part of the window is real data. A model trained at every
               position reads the first c steps, zeros after them, and is read at the last real
               patch ('pad'; 'window' is the same position with the whole window visible). Any
               other model gets the last c steps, and the missing ones before them are filled with
               zeros, with the first real value, with the mean of the real steps, or with that mean
               while the instance norm uses the real steps only ('zero', 'edge', 'mean',
               'observed').
    taps       Share of the mixing weight |k| at each tap of every fluxer layer, normalized per
               window and channel and averaged over the test set.
    orders     Test MSE of the trained model when the variables of the test set are relabeled (five
               random orders, a shift by one and the reversed order), and the largest change of any
               forecast value.
    errors     Test MSE of every variable, and by the time of day at which the forecast starts.
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from dataset.timehd import load_splits
from experiments.runner import evaluate, training_pair
from layers.backbone import Forecaster
from layers.fluxer import Fluxer
from main import load_config
from models import build_model, load_weights


def load_run(folder, name, device):
    """Model with the weights of a finished run, its config, test windows, batch size and record.

    Options that a run was made without keep their default, except `bias`: runs without it had none,
    or in TimesNet and U-Cast the value of `embedding_bias`.
    """
    with open(os.path.join(folder, f'{name}.json')) as f:
        record = json.load(f)
    cfg, _ = load_config(*(record['config'][k] for k in ('model', 'dataset', 'pred_len')))
    if hasattr(cfg, 'bias'):
        cfg.bias = record['config'].get('embedding_bias', False)
    vars(cfg).update(record['config'])
    torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
    model = build_model(cfg).to(device)
    load_weights(model, torch.load(os.path.join(folder, f'{name}.pt'), map_location='cpu'))
    test_set = load_splits(cfg.dataset, cfg.seq_len, cfg.pred_len, device, cfg.var_permute)[2]
    size = max(1, cfg.batch_size // cfg.accum_steps)
    mse = evaluate(model, test_set, size, 0, 1)['mse']
    if abs(mse / record['mse'] - 1) > 1e-3:
        raise SystemExit(f'{name}: test MSE {mse} instead of {record["mse"]}')
    return model.eval(), cfg, test_set, size, record


def filled(x, c, rule):
    """The window with only its last `c` steps real and the others filled by `rule`."""
    missing, real = x.shape[1] - c, x[:, x.shape[1] - c :]
    fill = {'zero': torch.zeros_like(real[:, :1]), 'edge': real[:, :1]}.get(
        rule, real.mean(1, keepdim=True)
    )
    return torch.cat([fill.expand(-1, missing, -1), real], dim=1)


def context_errors(model, x, x_mark, y, patch):
    """Summed squared errors of one batch, {c: {rule: error}}.

    They are those of the forecast of `y` or, for a model trained at every position, of the steps
    after c.
    """
    out = {c: {} for c in range(patch, x.shape[1] + 1, patch)}

    def add(c, rule, forecast, target):
        out[c][rule] = (forecast.double() - target.double()).pow(2).sum().item()

    if model.every_position:
        cfg = type('', (), {'every_position': True, 'pred_len': y.shape[1], 'patch_len': patch})
        window, target = training_pair(model, x, x_mark, y, cfg)
        for t, c in enumerate(out):
            seen = x.clone()
            seen[:, c:] = 0
            add(c, 'pad', model(seen, x_mark, all_positions=True)[:, t], target[:, t])
            add(c, 'window', window[:, t], target[:, t])
        return out
    for c in out:
        for rule in ('zero', 'edge', 'mean', 'observed'):
            if rule == 'observed':
                model.statistics = lambda z, c=c: Forecaster.statistics(z[:, z.shape[1] - c :])
            try:
                add(c, rule, model(filled(x, c, rule), x_mark), y)
            finally:
                vars(model).pop('statistics', None)
    return out


def contexts(model, cfg, test_set, size, device):
    """Test MSE by the number of real steps in the window, {c: {rule: MSE}}."""
    patch = 16
    total, n = {}, 0
    for index in torch.arange(len(test_set)).split(size):
        x, x_mark, y = test_set.batch(index)
        n += y.numel()
        for c, errors in context_errors(model, x, x_mark, y, patch).items():
            for rule, e in errors.items():
                total.setdefault(c, {}).setdefault(rule, 0.0)
                total[c][rule] += e
    return {c: {rule: e / n for rule, e in errors.items()} for c, errors in total.items()}


def taps(model, cfg, test_set, size, device):
    """Closure of every fluxer layer and the share of the mixing weight at each of its taps."""
    layers = {name: m for name, m in model.named_modules() if isinstance(m, Fluxer)}
    total, hooks = {name: 0.0 for name in layers}, []

    def probe(name, layer):
        def hook(_, inputs, output):
            k = F.silu(output).chunk(3, dim=-1)[1] if layer.dynamic else 0.0
            if layer.static_kernel is not None:
                k = k + layer.static_kernel(output.shape[1])
            share = k.abs() / k.abs().sum(1, keepdim=True).clamp(min=1e-30)
            total[name] = total[name] + share.double().mean((0, 2)) * len(output)

        return hook

    for name, layer in layers.items():
        hooks.append(layer.proj_in.register_forward_hook(probe(name, layer)))
    for index in torch.arange(len(test_set)).split(size):
        x, x_mark, _ = test_set.batch(index)
        model(x, x_mark)
    for hook in hooks:
        hook.remove()
    return {
        name: {'closure': layers[name].closure, 'share': (t / t.sum()).tolist()}
        for name, t in total.items()
    }


def orders(model, cfg, test_set, size, device):
    """Test MSE and largest change of a forecast value for several orders of the variables."""
    C = test_set.values.shape[1]
    index = {
        'original': np.arange(C),
        **{f'random {s}': np.random.default_rng(s).permutation(C) for s in range(101, 106)},
        'shifted': np.roll(np.arange(C), 1),
        'reversed': np.arange(C)[::-1].copy(),
    }
    index = {name: torch.as_tensor(p, device=device) for name, p in index.items()}
    total, change = dict.fromkeys(index, 0.0), dict.fromkeys(index, 0.0)
    for batch in torch.arange(len(test_set)).split(size):
        x, x_mark, y = test_set.batch(batch)
        for name, p in index.items():
            forecast = model(x[..., p], x_mark)
            if name == 'original':
                reference = forecast
            total[name] += (forecast - y[..., p]).double().pow(2).mean((1, 2)).sum().item()
            change[name] = max(change[name], (forecast - reference[..., p]).abs().max().item())
    return {
        name: {'mse': total[name] / len(test_set), 'largest_change': change[name]} for name in index
    }


def errors(model, cfg, test_set, size, device):
    """Test MSE of every variable and by the time of day at which the forecast starts."""
    stamps = test_set.stamps[:, 3]
    changes = (stamps[1:] != stamps[:-1]).nonzero().flatten() + 1
    per_hour = int((changes[1:] - changes[:-1]).mode().values)
    slots = 24 * per_hour
    first = int(changes[0])
    # The slot of the day of step i is (i + offset) % slots.
    offset = int(stamps[first]) * per_hour - first
    by_variable, by_start, count = 0.0, *torch.zeros(2, slots, dtype=torch.float64, device=device)
    for index in torch.arange(len(test_set)).split(size):
        x, x_mark, y = test_set.batch(index)
        e = (model(x, x_mark) - y).double().pow(2).mean(1)
        by_variable = by_variable + e.sum(0)
        slot = (index.to(device) + cfg.seq_len + offset) % slots
        by_start.index_add_(0, slot, e.mean(1))
        count.index_add_(0, slot, torch.ones_like(slot, dtype=torch.float64))
    return {
        'slots_per_hour': per_hour,
        'variable': (by_variable / len(test_set)).tolist(),
        'start': (by_start / count.clamp(min=1)).tolist(),
        'windows': count.tolist(),
    }


MEASUREMENTS = {'contexts': contexts, 'taps': taps, 'orders': orders, 'errors': errors}


@torch.no_grad()
def main(what, folder, out, names):
    """Make the measurement `what` on the runs `names` of a folder."""
    device = torch.device('cuda')
    os.makedirs(out, exist_ok=True)
    for name in names:
        model, cfg, test_set, size, record = load_run(folder, name, device)
        result = {
            'run': name,
            'measurement': what,
            'mse': record['mse'],
            'values': MEASUREMENTS[what](model, cfg, test_set, size, device),
        }
        with open(os.path.join(out, f'{what}_{name}.json'), 'w') as f:
            json.dump(result, f)
        print(f'[probe] {what} {name}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])

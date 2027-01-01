"""Training, validation and test of one run, on one GPU or on several with torchrun."""

import json
import math
import os
import random
import subprocess
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from dataset.timehd import load_splits
from layers.backbone import MixerBlock
from models import build_model, load_weights


def seed_everything(seed):
    """Seed Python, NumPy and torch, and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def code_version():
    """Commit of the running code, marked `-dirty` when tracked files differ from it."""

    def git(*args):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return subprocess.run(
            ['git', '-C', root, *args], capture_output=True, text=True
        ).stdout.strip()

    return (git('rev-parse', '--short', 'HEAD') or 'unknown') + (
        '-dirty' if git('status', '--porcelain', '--untracked-files=no') else ''
    )


# Older commits whose unfinished runs this code continues: nothing that those runs use has changed.
CONTINUES = ('fb84b64', '179b7bc')


class Diverged(RuntimeError):
    """The gradient is infinite or NaN."""

    EXIT_CODE = 3  # of main.py when this happens before the first epoch is finished


def can_continue(state, config, version):
    """Whether this code may continue a run from the checkpoint `state`.

    It needs the same code and the same settings. Checkpoints of the commits in CONTINUES may lack
    settings that were added since.
    """
    if state['commit'] == version:
        return state['config'] == config
    return state['commit'] in CONTINUES and state['config'].items() <= config.items()


def learning_rate(cfg, epoch):
    """Cosine decay, constant within an epoch."""
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * epoch / cfg.epochs)) / 2


def make_optimizer(model, cfg):
    """Adam with the settings of the config."""
    return torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def compile_blocks(model):
    """Fuse every `MixerBlock` of the model with torch.compile."""
    for module in model.modules():
        if isinstance(module, MixerBlock):
            module.compile_forward()


def all_sum(values, device):
    """Sums of `values` over all processes, as a list."""
    total = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(total)
    return total.tolist()


def training_pair(model, x, x_mark, y, cfg):
    """Forecast and target of a training batch, both [B, H, C].

    With `every_position` both are [B, N, H, C], and the target of position t are the H steps that
    follow its patch, which for all but the last position begin inside the window.
    """
    if not getattr(cfg, 'every_position', False):
        return model(x, x_mark), y
    following = torch.cat([x, y], dim=1).unfold(1, cfg.pred_len, 1)  # [B, L + 1, C, H]
    target = following[:, cfg.patch_len :: cfg.patch_len].transpose(2, 3)
    return model(x, x_mark, all_positions=True), target


def train_epoch(model, data, optimizer, cfg, epoch, rank, world):
    """One pass over the training windows, each exactly once; returns the training MSE.

    Every rank takes its share of the same shuffled batch and the loss is weighted per window, so
    the gradient is the mean over the global batch for any number of GPUs and any `accum_steps`.
    """
    model.train()
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(cfg.seed + epoch))
    total = 0.0
    for i in range(0, len(order), cfg.batch_size):
        batch = order[i : i + cfg.batch_size]
        share, weight = batch[rank::world], world / len(batch)  # DDP averages over the ranks
        if len(share) == 0:
            share, weight = batch[:1], 0.0  # keep this rank in step
        optimizer.zero_grad(set_to_none=True)
        chunks = share.chunk(cfg.accum_steps)
        for j, chunk in enumerate(chunks):
            with nullcontext() if world == 1 or j == len(chunks) - 1 else model.no_sync():
                x, x_mark, y = data.batch(chunk)
                forecast, target = training_pair(model, x, x_mark, y, cfg)
                errors = (forecast - target).pow(2).mean(tuple(range(1, target.dim()))).sum()
                loss = errors * weight
                # The regularizer of U-Cast, a mean over the windows of this pass.
                extra = getattr(getattr(model, 'module', model), 'extra_loss', None)
                if extra is not None:
                    loss = loss + extra * len(chunk) * weight
                loss.backward()
            total += errors.detach() * (weight > 0)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
        if not torch.isfinite(norm):  # the same on every rank
            raise Diverged(f'gradient norm {norm.item()} in step {i // cfg.batch_size + 1}')
        optimizer.step()
    return all_sum([float(total)], x.device)[0] / len(order)


@torch.no_grad()
def evaluate(model, data, batch_size, rank, world):
    """MSE and MAE over every window exactly once, of the model and of two trivial forecasts.

    These are the training mean ('zero', since the data are z-scored) and the last value held flat
    ('persistence').
    """
    model.eval()
    sums = torch.zeros(6, dtype=torch.float64)
    for index in torch.arange(len(data))[rank::world].split(batch_size):
        x, x_mark, y = data.batch(index)
        errors = (model(x, x_mark) - y, y, x[:, -1:] - y)
        pairs = ((e.pow(2).mean((1, 2)).sum(), e.abs().mean((1, 2)).sum()) for e in errors)
        sums += torch.stack([s for pair in pairs for s in pair]).double().cpu()
    names = ('mse', 'mae', 'mse_zero', 'mae_zero', 'mse_persistence', 'mae_persistence')
    return {k: v / len(data) for k, v in zip(names, all_sum(sums.tolist(), x.device))}


def run(cfg, name, out_dir):
    """Train, keep the epoch with the best validation MSE, test it once, write <name>.json.

    `<name>.last.pt` is written after every epoch and picked up by the next call with the same
    arguments, unless the code or the settings changed; it is removed when the run is finished. A
    run that diverges ends there and its best epoch is tested; without a finished epoch it fails.
    """
    distributed = 'RANK' in os.environ
    cuda = torch.cuda.is_available()
    if distributed:
        dist.init_process_group('nccl' if cuda else 'gloo')
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    device = (
        torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0))) if cuda else torch.device('cpu')
    )
    if cuda:
        torch.cuda.set_device(device)
    if cfg.batch_size % world:
        raise ValueError(f'batch_size {cfg.batch_size} is not divisible by {world} processes')

    def log(message):
        if rank == 0:
            print(message, flush=True)

    result_path = os.path.join(out_dir, f'{name}.json')
    state_path = os.path.join(out_dir, f'{name}.last.pt')
    if os.path.exists(result_path):
        log(f'[skip] {result_path} exists')
        if distributed:
            dist.destroy_process_group()
        return
    os.makedirs(out_dir, exist_ok=True)

    version = code_version()
    train_set, val_set, test_set = load_splits(
        cfg.dataset, cfg.seq_len, cfg.pred_len, device, cfg.var_permute
    )
    cfg.num_variables = train_set.values.shape[1]
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg.tf32
    seed_everything(cfg.seed)
    core = build_model(cfg).to(device)
    if cuda and cfg.compile:
        compile_blocks(core)
    model = core
    if distributed:
        model = DistributedDataParallel(core, device_ids=[device.index] if cuda else None)
    optimizer = make_optimizer(core, cfg)
    num_params = sum(p.numel() for p in core.parameters())
    log(
        f'[run] {name} | commit {version} | {num_params / 1e6:.3f} M parameters | '
        f'{world} x {device.type}, global batch {cfg.batch_size}, '
        f'{cfg.accum_steps} accumulation steps\n'
        f'[data] C={cfg.num_variables} windows {len(train_set)}/{len(val_set)}/{len(test_set)}\n'
        f'[config] {json.dumps(vars(cfg))}'
    )

    history, best, first_commit = [], {'val_mse': math.inf, 'epoch': -1, 'model': None}, version
    if os.path.exists(state_path):
        state = torch.load(state_path, map_location='cpu')
        if can_continue(state, vars(cfg), version):
            load_weights(core, state['model'])
            optimizer.load_state_dict(state['optimizer'])
            history, best = state['history'], state['best']
            first_commit = state.get('first_commit', state['commit'])
            log(f'[resume] after epoch {len(history)} of commit {state["commit"]}')
        else:
            log(f'[restart] {state_path} was written with another config or commit')

    # What fits in training fits here.
    eval_batch = max(1, cfg.batch_size // world // cfg.accum_steps)

    def finished():
        return len(history) >= cfg.epochs or len(history) - 1 - best['epoch'] >= cfg.patience

    diverged = None
    while not finished():
        epoch = len(history)
        # Every epoch has its own seed, so that dropout is the same after a resume.
        seed_everything(cfg.seed + 1000 * (epoch + 1) + rank)
        for group in optimizer.param_groups:
            group['lr'] = learning_rate(cfg, epoch)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        try:
            train_mse = train_epoch(model, train_set, optimizer, cfg, epoch, rank, world)
        except Diverged as error:
            if best['model'] is None:
                raise
            diverged = epoch + 1
            log(f'[diverged] epoch {diverged}: {error}; testing epoch {best["epoch"] + 1}')
            break
        seconds = time.time() - start
        val_mse = evaluate(core, val_set, eval_batch, rank, world)['mse']
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None
        history.append(
            {
                'lr': learning_rate(cfg, epoch),
                'train_mse': train_mse,
                'val_mse': val_mse,
                'seconds': round(seconds, 1),
                'peak_memory_gb': peak,
            }
        )
        if val_mse < best['val_mse']:
            best = {
                'val_mse': val_mse,
                'epoch': epoch,
                'model': {k: v.detach().cpu().clone() for k, v in core.state_dict().items()},
            }
        log(
            f'[epoch {epoch + 1}] '
            + ' '.join(f'{k}={v:.6g}' for k, v in history[-1].items() if v is not None)
            + (' *' if best['epoch'] == epoch else '')
        )
        if rank == 0:
            torch.save(
                {
                    'config': vars(cfg),
                    'commit': version,
                    'first_commit': first_commit,
                    'history': history,
                    'best': best,
                    'model': core.state_dict(),
                    'optimizer': optimizer.state_dict(),
                },
                state_path + '.tmp',
            )
            os.replace(state_path + '.tmp', state_path)

    load_weights(core, best['model'])
    test = evaluate(core, test_set, eval_batch, rank, world)
    log('[test] ' + ' '.join(f'{k}={v:.6f}' for k, v in test.items()))
    if rank == 0:
        record = {
            'name': name,
            'commit': version,
            'first_commit': first_commit,
            'torch': torch.__version__,
            'device': torch.cuda.get_device_name() if cuda else 'cpu',
            'world_size': world,
            'num_params': num_params,
            'num_params_static_kernel': sum(
                p.numel() for n, p in core.named_parameters() if 'static_kernel' in n
            ),
            'best_epoch': best['epoch'] + 1,
            'best_val_mse': best['val_mse'],
            'diverged_in_epoch': diverged,
            **test,
            'config': vars(cfg),
            'history': history,
        }
        torch.save(best['model'], os.path.join(out_dir, f'{name}.pt'))
        with open(result_path + '.tmp', 'w') as f:
            json.dump(record, f, indent=2)
        os.replace(result_path + '.tmp', result_path)
        os.remove(state_path)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()

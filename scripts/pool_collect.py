"""Bring what all accounts have produced in the pool (scripts/pool.py) together in one folder.

    python pool_collect.py <shared folder of the pool> <target>

For every run of the pool: the result and its model from the account that finished it, or else the
newest checkpoint, goes to <target>/runs; the logs go to <target>/logs/runs, <run>.<account>.log for
those that are not chenheng's. Every copy is read back and compared by sha256. Files that are equal
already are left alone, a finished result is never overwritten, nothing is deleted. Can be repeated,
also while runs are going on.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archive_sync import copy, digest


def main(shared, target):
    """Copy the files of the pool `shared` into `target` and compare them."""
    with open(os.path.join(shared, 'folders.txt')) as f:
        # A folder called archive is a target, not a source.
        folders = dict(line.split() for line in f if not line.startswith('archive '))
    with open(os.path.join(shared, 'names.txt')) as f:
        names = f.read().split()
    runs, logs = os.path.join(target, 'runs'), os.path.join(target, 'logs', 'runs')
    pairs, finished, resumable, missing = [], 0, 0, []
    for name in names:
        by = [
            a
            for a, folder in folders.items()
            if os.path.exists(os.path.join(folder, f'{name}.json'))
        ]
        if by:
            finished += 1
            pairs += [
                (os.path.join(folders[by[0]], name + end), os.path.join(runs, name + end))
                for end in ('.pt', '.json')
            ]
        else:
            states = [os.path.join(folder, f'{name}.last.pt') for folder in folders.values()]
            states = [path for path in states if os.path.exists(path)]
            resumable += bool(states)
            # An account in the pool fetches checkpoints itself.
            if states and runs not in folders.values():
                newest = max(states, key=os.path.getmtime)
                pairs.append((newest, os.path.join(runs, f'{name}.last.pt')))
            if not states:
                missing.append(name)
        for account, folder in folders.items():
            log = os.path.join(os.path.dirname(folder), 'logs', 'runs', f'{name}.log')
            suffix = '' if account == 'chenheng' else f'.{account}'
            if os.path.exists(log):
                pairs.append((log, os.path.join(logs, f'{name}{suffix}.log')))
    pairs = [(a, b) for a, b in pairs if os.path.abspath(a) != os.path.abspath(b)]
    with ProcessPoolExecutor(8) as pool:
        here, there = (list(pool.map(digest, column)) for column in zip(*pairs))
        new = [pair for pair, a, b in zip(pairs, here, there) if a != b]
        kept = [
            b for (_, b), old in zip(pairs, there) if b.endswith('.json') and old and (_, b) in new
        ]
        if kept:
            sys.exit(f'another result is there already: {kept}')
        bad = [b for (_, b), (read, written) in zip(new, pool.map(copy, new)) if read != written]
    print(
        f'{len(names)} runs of the pool: {finished} finished, {resumable} with a checkpoint, '
        f'{len(missing)} not started'
    )
    print(f'{len(pairs)} files, {len(new)} copied and read back, {len(bad)} differ')
    sys.exit(bool(bad))


if __name__ == '__main__':
    main(*sys.argv[1:])

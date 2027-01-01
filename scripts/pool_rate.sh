#!/bin/bash
# Give runs of a pool another learning rate.
#
#     scripts/pool_rate.sh <pool folder> <rate, or "default"> <run name> ...
#
# For the account that owns the pool. Changes the lines and the names of these runs. The rule is in
# scripts/make_queue.py; a run that is under way has to be stopped with scripts/pool_drop.sh.

pool=$1 rate=$2
shift 2
cd "$pool" || exit 1
python3 - "$rate" "$@" <<'PY'
import re
import sys

rate, changed = sys.argv[1], sys.argv[2:]
with open('names.txt') as names, open('queue.txt') as queue:
    names, lines = names.read().split(), queue.read().splitlines()
assert len(names) == len(lines)
for name in changed:
    i = names.index(name)
    lines[i] = re.sub(r' lr=\S+', '', lines[i])
    seed = re.search(r'_s\d+(?=_|$)', name)[0]
    head, options = name.split(seed)[0] + seed, re.sub(r'_lr=[0-9.e-]+', '', name).split(seed)[1]
    options = re.findall(r'(?:^|_)((?:[a-z]+_)*[a-z]+=[^_]+)', options)
    if rate != 'default':
        lines[i] += f' lr={rate}'
        options.append(f'lr={rate}')
    names[i] = '_'.join([head, *sorted(options)])
    print(names[i], '|', lines[i])
assert len(set(names)) == len(names)
for path, content in (('names.txt', names), ('queue.txt', lines)):
    with open(path + '.new', 'w') as f:
        f.write('\n'.join(content) + '\n')
PY
[ -s names.txt.new ] && [ -s queue.txt.new ] &&
    mv names.txt.new names.txt && mv queue.txt.new queue.txt && echo replaced

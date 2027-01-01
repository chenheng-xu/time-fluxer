#!/bin/bash
# End runs of a pool (scripts/pool.py) on this node.
#
#     scripts/pool_drop.sh <folder of the account in the pool> "<arguments up to --out_dir>" ...
#
# A worker starts a run that died once more, so this ends it twice. The run is then marked failed,
# and the worker takes the next one.

folder=$1
shift
for round in 1 2; do
    for arguments in "$@"; do
        for p in $(pgrep -u "$USER" -f "main.py $arguments --out_dir $folder"); do
            kill -9 "$p"
        done
    done
    [ $round = 1 ] && sleep 38
done

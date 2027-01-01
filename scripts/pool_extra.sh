#!/bin/bash
# One more worker on a GPU that a pool job already uses.
#
#     CUDA_VISIBLE_DEVICES=<gpu> scripts/pool_extra.sh <shared folder> <account> <file with names>
#
# It takes only the runs named in the file. Its caches stay on the node.

here=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
shared=$1 account=$2 names=$3
export TIF_CODE=$shared/$account/code TMPDIR=/tmp
cd "$TIF_CODE" && source scripts/env.sh || exit 1
commit=$(git rev-parse --short HEAD)
echo "[worker] $(date) $(hostname) $commit gpu $CUDA_VISIBLE_DEVICES, runs of $names"
exec "$PYTHON" "$here/pool.py" "$shared" "$account" \
    --control "$shared/$account/control-extra" --only "$names"

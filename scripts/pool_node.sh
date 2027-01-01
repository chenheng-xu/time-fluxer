#!/bin/bash
# The part of a pool job (scripts/pool.sbatch) on one node: one worker per GPU.
#
#     scripts/pool_node.sh <shared folder> <account> <control file>
#
# Ends when the first worker ends, which stops the others.

here=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
shared=$1 account=$2 control=$3
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
echo "[node] $(hostname) GPUs $CUDA_VISIBLE_DEVICES, $(nproc) cores"

log=$shared/$account/logs/warm-$SLURM_JOB_ID-$(hostname).log
bash "$here/warm.sh" "$TIF_CODE" 4400 > "$log" 2>&1 &
warm=$!
disown $warm # so that "wait" is for the workers alone

trap '' TERM # the workers get the signal too and end by themselves
for g in "${gpus[@]}"; do
    (
        trap - TERM
        export CUDA_VISIBLE_DEVICES=$g
        exec "$PYTHON" "$here/pool.py" "$shared" "$account" --control "$control"
    ) &
done
wait -n
echo "[stop] $(date) $(hostname): a worker ended with $?"
echo stop > "$control"
wait
kill $warm

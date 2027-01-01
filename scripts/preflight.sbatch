#!/bin/bash
# Checks before a new protocol runs, in one job with a share of the work on each of four GPUs.
#
#     sbatch scripts/preflight.sbatch
#
# The compiled blocks against the plain ones, then memory and speed of the four priority models on
# random data of the real shapes (experiments/preflight.py).
#SBATCH --partition=h100
#SBATCH --job-name=ftft-preflight
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/ddn/chenheng/tif/logs/%x-%j.out

source scripts/env.sh
echo "[job] $(date) $(hostname) $(git rev-parse --short HEAD)"
P="$PYTHON -m experiments.preflight"
shares=(
    "$PYTHON -m unittest discover -v -k Compiled tests; $P TiF-V AirQuality,Solar"
    "$P iTransformer AirQuality,Solar,Traffic-CA; $P TiF-V Traffic-CA"
    "$P PatchTST Traffic-CA,Solar,Temp,Wind,Meter,Atec,AirQuality"
    "$P TiF-T Traffic-CA,Solar,Temp,Wind,Meter,Atec,AirQuality"
)
pids=()
rc=0
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=8 bash -c "${shares[$i]}" 2>&1 | sed "s/^/[$i] /" &
    pids+=($!)
done
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
echo "[done] $(date) $rc"
exit $rc

#!/bin/bash
# One job with four GPUs that works through a queue file and submits its own successor.
#
#     sbatch scripts/train.sbatch
#
# To be submitted from a checkout that will not change while the job runs. The GPUs are on one node
# if possible and otherwise on as few as possible. The queue is $TIF_DDN/queue.txt, a copy of
# manifests/queue.txt that may be replaced while the job runs. By day (8:00 to 18:00 in Los Angeles)
# it may start a second job ftft2 with four more GPUs on the same queue; see experiments/job.py.
# To stop everything: scancel -u $USER -n ftft,ftft2
#SBATCH --partition=h100
#SBATCH --job-name=ftft
#SBATCH --gpus=4
#SBATCH --nodes=1-4
#SBATCH --use-min-nodes
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=48G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --no-requeue
#SBATCH --output=/mnt/ddn/chenheng/tif/logs/%x-%j.out

source scripts/env.sh
echo "[job] $(date) $(hostname) $(git rev-parse --short HEAD) $SLURM_JOB_NODELIST"
exec "$PYTHON" -m experiments.job "$TIF_DDN/queue.txt" \
    --out_dir "$TIF_DDN/runs" --log_dir "$TIF_DDN/logs/runs" \
    --script scripts/train.sbatch --extra_gpus 4 "$@"

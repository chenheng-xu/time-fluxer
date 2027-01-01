#!/bin/bash
# A job on a shared pool (scripts/pool.py): one worker per GPU until the time in <pool>/until.
#
#     sbatch --gpus=N --nodes=1-N --time=<minutes> --output=<log> \
#         scripts/pool.sbatch <pool> <account> <folder of the scripts>
#
# <pool>/<account>/code is a copy of the training code that belongs to the account. When a worker
# finds no open run the job ends, so that no GPU is left without work; the other runs stay in the
# pool.
#SBATCH --partition=h100
#SBATCH --job-name=ftft
#SBATCH --use-min-nodes
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=48G
#SBATCH --no-requeue

shared=$1 account=$2 here=$3 job=$SLURM_JOB_ID
export TIF_CODE=$shared/$account/code
cd "$TIF_CODE" && source scripts/env.sh || exit 1
gpus=$(scontrol -o show job "$job" | grep -oE 'AllocTRES=[^ ]*' |
    grep -oE 'gres/gpu=[0-9]+' | head -1 | cut -d= -f2)
echo "[job] $(date) $SLURM_JOB_NODELIST $(git rev-parse --short HEAD) ${gpus:-0} GPUs"

# The steps below ask for their own shape, so nothing of the job may reach them.
for v in $(compgen -e | grep -E '^(SLURM_|SBATCH_|SRUN_|CUDA_)' | grep -vx SLURM_CONF); do
    unset "$v"
done
control=$shared/$account/control-$job
echo run > "$control"

# One line per node: its name and its GPUs in this job.
scontrol show job -d "$job" | grep -E "^ +Nodes=" | while read -r line; do
    g=$(sed -nE "s/.*GRES=[^ ]*gpu(:[^:( ]+)?:([0-9]+).*/\2/p" <<< "$line")
    for h in $(scontrol show hostnames "$(sed -E "s/^ *Nodes=([^ ]+).*/\1/" <<< "$line")"); do
        echo "$h $g"
    done
done > "$control.nodes"

# One step per node: single-GPU steps cannot always be placed in a job over several nodes.
while read -r h g; do
    srun --jobid="$job" --nodes=1 --ntasks=1 --nodelist="$h" --whole --gres="gpu:$g" \
        --kill-on-bad-exit=0 \
        bash "$here/pool_node.sh" "$shared" "$account" "$control" < /dev/null &
done < "$control.nodes"
wait -n
echo "[stop] $(date) the first node has ended"
echo stop > "$control"
wait
rm -f "$control" "$control.nodes"
echo "[end] $(date)"

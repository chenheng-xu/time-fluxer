#!/bin/bash
# Copy what a pool has produced into one folder (scripts/pool_collect.py).
#
#     sbatch --output=<log> scripts/pool_collect.sbatch <scripts> <pool> <target> [sums]
#
# <scripts> is the folder of this file. With "sums" the checksums of the target are written anew.
#SBATCH --partition=h100
#SBATCH --job-name=tm-tif-copy
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00

scripts=$1 pool=$2 target=$3
umask 022
echo "[job] $(date) $(hostname) -> $target"
/usr/bin/python3 -I "$scripts/pool_collect.py" "$pool" "$target"
rc=$?
if [ "$4" = sums ] && [ $rc = 0 ]; then
    cd "$target" && find . -type f ! -path './repo/.git/*' ! -name 'SHA256SUMS*' -print0 |
        sort -z | xargs -0 -P 8 -n 40 sha256sum | sort -k2 > SHA256SUMS.new &&
        mv SHA256SUMS.new SHA256SUMS
    echo "$(wc -l < SHA256SUMS) files in SHA256SUMS"
fi
echo "[job] $(ls "$target"/runs/*.json | wc -l) results in $target/runs, end rc $rc $(date +%T)"
exit $rc

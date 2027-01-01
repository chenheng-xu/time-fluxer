#!/bin/bash
# Paths and environment on the H100 cluster, sourced by the job scripts.
export TIF_DDN=/mnt/ddn/chenheng/tif
export TIMEHD_ROOT=/mnt/ddn/chenheng/tsf/data/TimeHD
export PYTHON=/mnt/ddn/chenheng/envs/tsf/bin/python
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8

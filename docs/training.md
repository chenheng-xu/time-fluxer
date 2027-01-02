[← Time Fluxer](../README.md)

# Training

`configs/train.yaml` holds the protocol of every model, and `configs/<model>.yaml` may only add keys
of the architecture:

- Adam without weight decay, cosine from 1e-3 to 1e-6 over 20 epochs without warmup, clipping at 5,
  stop after 5 epochs without a better validation MSE.
- The rate is 5e-4, then 1e-4, only for a cell whose first epoch is unusable. The rule and these
  cells are in `scripts/make_queue.py`.
- The batch size is global: 32 windows per step for every dataset and any number of GPUs. An
  out-of-memory error stops the run instead of shrinking the batch; `--accum_steps` splits a batch
  to fit memory and leaves the gradient unchanged. One GPU per run is enough, so several GPUs are
  best used for several runs.
- On the GPU the mixer blocks of the shared shell are fused with `torch.compile` (`compile`) and
  matrix products use TF32 (`tf32`); weights, activations and all other operations stay FP32.
  `tests/test_compile.py` compares both with plain FP32.

```bash
export TIMEHD_ROOT=/path/to/TimeHD      # the Time-HD csv files
python -m dataset.timehd Solar          # parse a csv into the cache, once per dataset
python main.py --model TiF-V --dataset Solar --pred_len 96 --seed 42
python main.py --model TiF-V --dataset Solar --pred_len 96 static_kernel=none     # any config key
torchrun --standalone --nproc_per_node=2 main.py --model TiF-V --dataset Solar --pred_len 96
```

A run writes `runs/<name>.json` (metrics, full config, commit, time and memory per epoch) and the
best weights. It saves its state after every epoch: the same command resumes an interrupted run and
skips a finished one. A run whose gradient becomes infinite or NaN ends there; the epoch with the
best validation MSE is tested and `diverged_in_epoch` says when it happened. Without a finished
epoch there is nothing to test and the run fails.

## Names of the runs

The name is `<model>_<dataset>_L<lookback>_H<horizon>_s<seed>` and the options given on the command
line. Some finished runs were named before a default or a name changed:

- PatchTST, iTransformer and TiF without `bias=True` have no bias in the embedding and, for TiF, in
  the two projections of the fluxer; `bias=false` gives these models.
- PatchTST without `block_norm` has LayerNorm.
- TSMixer without `block_norm` has BatchNorm, and without `revin_affine` a learned scale and shift.
- TimesNet without `calendar` has no calendar; `embedding_bias` is the earlier name of its `bias`.

`models.load_weights` also reads checkpoints with earlier names of the parts.

## Many runs

A queue file lists one run per line; `scripts/make_queue.py` writes the current one.

```bash
python scripts/make_queue.py > manifests/queue.txt
python -m experiments.queue manifests/queue.txt --out_dir runs --log_dir logs
```

- **One worker per GPU:** any number of workers take runs from the queue until none is left, and
  lines can be added while they work.
- **One Slurm account:** `scripts/train.sbatch` is a job with four GPUs, on one node or several,
  that submits its own successor and by day a second job (`experiments/job.py`). `scripts/fit.sh`
  runs from cron and fits a waiting job to the free GPUs. `scripts/preflight.sbatch` measures memory
  and speed first.
- **Several jobs or accounts:** they share one queue through a folder (`scripts/pool.py`). Each
  worker claims the next open line, and a run that was stopped goes on from its newest saved epoch
  wherever that lies. `scripts/pool_open.sh <folder> list` shows the state. `scripts/pool_watch.sh`
  submits `scripts/pool.sbatch` while GPUs are free and lines are open, and `scripts/pool_node.sh`
  is the part of that job on one node. `scripts/warm.sh` keeps the environment and the data in the
  memory of each node, because a run that cannot start within ten minutes counts as failed.
- **Changes while a pool runs:** `scripts/pool_rate.sh` gives a run another learning rate,
  `scripts/pool_drop.sh` ends a run, `scripts/pool_extra.sh` adds workers to a running job, and
  `scripts/pool_collect.sbatch` copies the finished runs to one folder and compares checksums.

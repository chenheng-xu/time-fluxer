"""Training, resuming, the queue and the Slurm job, with tiny runs on the CPU and a fake Slurm."""

import glob
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from dataset.timehd import read_npy
from experiments import job
from experiments.runner import can_continue, train_epoch
from main import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMALL = ['d_model=32', 'd_ff=32', 'epochs=4', 'lr=0.003']


def small(*overrides):
    """The settings of a tiny run, with `overrides` replacing the defaults."""
    return list({o.split('=')[0]: o for o in (*SMALL, *overrides)}.values())


def task(model, horizon, *overrides, dataset='AirQuality'):
    """A line of the queue for a tiny run."""
    options = ' '.join(small(*overrides))
    return f'--model {model} --dataset {dataset} --pred_len {horizon} {options}'


def utc(*time):
    """Seconds since 1970 of a time in UTC."""
    return datetime(*time, tzinfo=timezone.utc).timestamp()


def wait_for(pattern, count=1, seconds=120):
    """Wait until so many files match the pattern."""
    deadline = time.time() + seconds
    while time.time() < deadline and len(glob.glob(pattern)) < count:
        time.sleep(0.02)


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.makedirs(f'{cls.tmp.name}/data/cache')
        rng, t = np.random.default_rng(0), np.arange(420)
        waves = np.sin(2 * np.pi * (t[:, None] / 24 + rng.random(5)))
        waves += 0.1 * rng.standard_normal((420, 5))
        np.save(f'{cls.tmp.name}/data/cache/Air_Quality.npy', waves.astype(np.float32))
        stamps = np.stack([t // 720 + 1, t // 24 % 30 + 1, t // 24 % 7, t % 24], 1)
        np.save(f'{cls.tmp.name}/data/cache/Air_Quality_stamp.npy', stamps.astype(np.float32))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def env(self, path='', **changes):
        """Environment of a run on the CPU with the data of these tests."""
        return {
            **os.environ,
            'TIMEHD_ROOT': f'{self.tmp.name}/data',
            'OMP_NUM_THREADS': '1',
            'CUDA_VISIBLE_DEVICES': '',
            'PATH': path + os.environ['PATH'],
            **changes,
        }

    def train(self, out, *overrides, model='TiF-V', processes=1, accum_steps=1, stop_after=None):
        """Record of a tiny run with its log, or None if it is killed after an epoch."""
        launcher = [sys.executable]
        if processes > 1:
            launcher += (
                f'-m torch.distributed.run --standalone --nproc_per_node={processes}'.split()
            )
        env, out_dir = self.env(), f'{self.tmp.name}/{out}'
        options = f'--model {model} --dataset AirQuality --pred_len 12 --accum_steps {accum_steps}'
        command = [*launcher, 'main.py', *options.split(), '--out_dir', out_dir, *small(*overrides)]
        if stop_after:
            process = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True
            )
            for line in process.stdout:
                if line.startswith(f'[epoch {stop_after + 1}]'):
                    process.kill()
            process.wait()
            process.stdout.close()
            self.assertEqual(glob.glob(f'{out_dir}/*.json'), [])
            return None
        done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(glob.glob(f'{out_dir}/*.last.pt'), [])
        with open(glob.glob(f'{out_dir}/*.json')[0]) as f:
            return {**json.load(f), 'log': done.stdout}

    def test_a_killed_run_resumes_to_the_same_result(self):
        whole = self.train('whole', 'epochs=8')
        self.assertLess(whole['mse'], 0.5 * whole['mse_zero'])
        self.train('resumed', 'epochs=8', stop_after=2)
        resumed = self.train('resumed', 'epochs=8')
        self.assertIn('[resume] after epoch', resumed['log'])
        self.assertEqual(resumed['mse'], whole['mse'])
        self.assertIn('[skip]', self.train('resumed', 'epochs=8')['log'])

    def test_running_statistics_survive_a_restart(self):
        options = dict(model='PatchTST')
        whole = self.train('bn_whole', 'epochs=8', 'block_norm=batch', **options)
        self.assertLess(whole['mse'], 0.5 * whole['mse_zero'])
        self.train('bn_resumed', 'epochs=8', 'block_norm=batch', stop_after=2, **options)
        resumed = self.train('bn_resumed', 'epochs=8', 'block_norm=batch', **options)
        self.assertIn('[resume] after epoch', resumed['log'])
        self.assertEqual(resumed['mse'], whole['mse'])

    def test_a_state_of_other_code_is_not_resumed(self):
        whole = self.train('restart_whole', 'epochs=8')
        self.train('restarted', 'epochs=8', stop_after=2)
        (path,) = glob.glob(f'{self.tmp.name}/restarted/*.last.pt')
        state = torch.load(path, map_location='cpu')
        torch.save({**state, 'commit': 'other'}, path)
        restarted = self.train('restarted', 'epochs=8')
        self.assertIn('[restart]', restarted['log'])
        self.assertEqual(restarted['mse'], whole['mse'])

    def test_a_run_that_diverges_tests_its_best_epoch(self):
        whole = self.train('steady', 'epochs=8')
        self.assertIsNone(whole['diverged_in_epoch'])
        self.train('diverged', 'epochs=8', stop_after=2)
        (path,) = glob.glob(f'{self.tmp.name}/diverged/*.last.pt')
        state = torch.load(path, map_location='cpu')
        done = len(state['history'])
        broken = {k: v * math.inf for k, v in state['model'].items()}
        torch.save({**state, 'model': broken}, path)
        diverged = self.train('diverged', 'epochs=8')
        self.assertEqual(
            (diverged['diverged_in_epoch'], len(diverged['history'])), (done + 1, done)
        )
        self.assertEqual(
            (diverged['best_epoch'], diverged['best_val_mse']),
            (state['best']['epoch'] + 1, state['best']['val_mse']),
        )
        self.assertLess(diverged['mse'], 2 * diverged['mse_zero'])
        # In the first epoch there is nothing to test.
        with self.assertRaisesRegex(AssertionError, 'Diverged'):
            self.train('diverged_at_once', 'lr=1e30')

    def test_other_code_is_continued_only_if_it_is_named(self):
        config = vars(load_config('TiF-V', 'AirQuality', 12)[0])
        # A setting that was added since then does not matter, another value does.
        older = {k: v for k, v in config.items() if k != 'kernel_rank'}
        with mock.patch('experiments.runner.CONTINUES', ('named',)):
            for commit, saved, expected in (
                ('named', older, True),
                ('other', older, False),
                ('new', older, False),
                ('named', {**older, 'lr': 1.0}, False),
            ):
                state = {'commit': commit, 'config': saved}
                self.assertEqual(can_continue(state, config, 'new'), expected)

    def test_processes_and_accumulation_do_not_change_the_result(self):
        # Without BatchNorm, whose statistics depend on the split.
        for model, extra in (('TiF-V', ()), ('PatchTST', ('block_norm=layer',))):
            options = ('dropout=0', *extra)
            one = self.train(f'one-{model}', *options, model=model)
            two = self.train(f'two-{model}', *options, model=model, processes=2, accum_steps=2)
            self.assertEqual((one['world_size'], two['world_size']), (1, 2))
            for a, b in zip(one['history'], two['history']):
                self.assertAlmostEqual(a['val_mse'], b['val_mse'], delta=1e-4 * a['val_mse'])
            self.assertAlmostEqual(one['mse'], two['mse'], delta=1e-4 * one['mse'])

    def test_the_regularizer_of_a_model_joins_the_loss(self):
        class Constant(torch.nn.Module):
            """Forecasts w for the target 3, with the regularizer 5 w."""

            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(()))

            def forward(self, x, x_mark):
                self.extra_loss = 5 * self.w
                return self.w.expand(len(x), 2, 1)

        class Data:
            """Four windows of one variable."""

            def __len__(self):
                return 4

            def batch(self, index):
                return torch.zeros(len(index), 2, 1), None, torch.full((len(index), 2, 1), 3.0)

        for accum in (1, 3):
            cfg = SimpleNamespace(seed=0, batch_size=4, accum_steps=accum, clip_norm=100.0)
            model = Constant()
            optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
            mse = train_epoch(model, Data(), optimizer, cfg, 0, 0, 1)
            self.assertAlmostEqual(mse, 9.0)  # reported without the regularizer
            self.assertAlmostEqual(model.w.item(), 6.0 - 5.0, places=5)

    def workers(self, out, lines, count, *options, path=''):
        """Folder of a queue made of `lines`, and a function that starts `count` workers on it."""
        folder = f'{self.tmp.name}/{out}'
        os.makedirs(folder)
        with open(f'{folder}/manifest.txt', 'w') as f:
            f.write('\n'.join(lines))
        command = [sys.executable, '-m', 'experiments.queue', f'{folder}/manifest.txt']
        command += ['--out_dir', f'{folder}/runs', '--log_dir', f'{folder}/logs', *options]
        env = self.env(path, SLURM_JOB_ID='', SLURM_ARRAY_JOB_ID='')
        quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def start():
            return [subprocess.Popen(command, cwd=ROOT, env=env, **quiet) for _ in range(count)]

        return folder, start

    def ends(self, folder):
        """Endings of the files in the folder of the runs."""
        return sorted(name.rsplit('.', 1)[1] for name in os.listdir(f'{folder}/runs'))

    def test_workers_share_a_queue_and_survive_a_failed_run(self):
        folder, start = self.workers(
            'queue',
            [
                task('TiF-V', 12, dataset='Atec'),  # has no data
                task('TiF-V', 12),
                task('iTransformer', 12),
            ],
            2,
        )
        self.assertEqual([p.wait() for p in start()], [0, 0])
        self.assertEqual(self.ends(folder), ['failed', 'json', 'json', 'pt', 'pt'])

    def test_a_stopped_worker_releases_its_run(self):
        folder, start = self.workers(
            'stopped', [task('TiF-V', 12, 'epochs=100', 'patience=100')], 1
        )
        (worker,) = start()
        wait_for(f'{folder}/runs/*.last.pt')
        worker.terminate()
        self.assertEqual(worker.wait(), 75)
        self.assertEqual({'claim', 'failed', 'json'} & set(self.ends(folder)), set())
        self.assertEqual(start()[0].wait(), 0)
        self.assertEqual(len(glob.glob(f'{folder}/runs/*.json')), 1)
        with open(glob.glob(f'{folder}/logs/*.log')[0]) as f:
            self.assertIn('[resume] after epoch', f.read())

    def single(self, out, line, *options, path=''):
        """Start one run as a task of another dispatcher (experiments/task.py)."""
        folder = f'{self.tmp.name}/{out}'
        command = [sys.executable, '-m', 'experiments.task', '--pause', '0']
        command += ['--out_dir', f'{folder}/runs', '--log_dir', f'{folder}/logs']
        return folder, subprocess.Popen(
            [*command, *options, *line.split()],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            text=True,
            env=self.env(path),
        )

    def test_a_task_that_is_stopped_resumes_and_finishes(self):
        line = task('TiF-V', 12, 'epochs=100', 'patience=100')
        folder, process = self.single('task', line)
        wait_for(f'{folder}/runs/*.last.pt')
        process.terminate()
        process.communicate()
        self.assertEqual(
            (process.returncode, [e for e in self.ends(folder) if e != 'tmp']), (143, ['pt'])
        )
        for start in ('[resume] after epoch', '[skip]'):
            process = self.single('task', line)[1]
            self.assertIn('[done]', process.communicate()[0])
            self.assertEqual((process.returncode, self.ends(folder)), (0, ['json', 'pt']))
            with open(glob.glob(f'{folder}/logs/*.log')[0]) as f:
                self.assertIn(start, f.read())

    def test_a_task_that_fails_is_tried_twice_unless_it_diverged(self):
        no_load = f'{self.stub("task_bin", **{"nvidia-smi": "echo 0"})}:'
        endless = task('TiF-V', 12, 'epochs=3000', 'patience=3000')
        for out, line, outcome, tries, options, path in (
            ('no_data', task('TiF-V', 12, dataset='Atec'), '[failed]', 2, [], ''),
            ('infinite', task('TiF-V', 12, 'lr=1e30'), '[diverged]', 1, [], ''),
            ('no_load', endless, '[idle]', 2, ['--idle_limit', '1'], no_load),
        ):
            folder, process = self.single(out, line, *options, path=path)
            words = [row.split()[0] for row in process.communicate()[0].splitlines()]
            self.assertEqual((process.returncode, words), (1, ['[start]', outcome] * tries))
            self.assertIn('failed', self.ends(folder))

    def test_tasks_can_be_added_while_a_worker_runs(self):
        twice = task('TiF-V', 12) + ' lr=0.1'
        folder, start = self.workers('added', ['not a task', twice, task('TiF-V', 12)], 1)
        (worker,) = start()
        wait_for(f'{folder}/runs/*.claim')
        with open(f'{folder}/manifest.txt', 'a') as f:
            f.write('\n' + task('TiF-T', 12) + '\n')
        self.assertEqual(worker.wait(), 0)
        self.assertEqual(len(glob.glob(f'{folder}/runs/*.json')), 2)

    def stub(self, folder, **commands):
        """Folder with fake versions of shell commands."""
        os.makedirs(f'{self.tmp.name}/{folder}')
        for name, body in commands.items():
            path = f'{self.tmp.name}/{folder}/{name}'
            with open(path, 'w') as f:
                f.write(f'#!/bin/sh\n{body}\n')
            os.chmod(path, 0o755)
        return f'{self.tmp.name}/{folder}'

    def test_an_idle_gpu_stops_the_run_which_fails_the_second_time(self):
        stub = self.stub('idle_bin', **{'nvidia-smi': 'echo 0'})
        line = '--model TiF-V --dataset AirQuality --pred_len 12'
        folder, start = self.workers('idle', [line], 1, '--idle_limit', '1', path=f'{stub}:')
        self.assertEqual(start()[0].wait(), 0)
        self.assertEqual(self.ends(folder), ['failed', 'idle'])

    def job(self, folder, gpus, *options, signal_at=None, free=3):
        """Run experiments/job.py without GPUs or Slurm.

        Returns its exit code and the Slurm calls that it made.
        """
        folder = f'{self.tmp.name}/{folder}'
        calls = f'{folder}/calls'
        open(calls, 'w').close()
        if not os.path.exists(f'{folder}_bin'):
            self.stub(
                f'{os.path.basename(folder)}_bin',
                scancel=f'echo scancel $* >> {calls}',
                sbatch=f'echo sbatch $* $SLURM_CONF $SLURM_JOB_NAME >> {calls}; echo 7',
                squeue='case "$*" in *PD*) ;; *Priority*) echo 100;; '
                '*"-n "*) echo 5;; *) echo 5; echo 6;; esac',
                sinfo='echo "node1 mixed 8/$((FREE * 8))/0/64 gpu:8(S:0-1) '
                'gpu:(null):$((8 - FREE))(IDX:0)"',
                scontrol='case $1 in -o) echo "JobId=5 ReqTRES=cpu=1,gres/gpu=9 '
                'AllocTRES=cpu=8,gres/gpu=$GPUS A=1";; '
                f'*) echo scontrol $* >> {calls};; esac',
                srun='while case $1 in --*) true;; *) false;; esac; do shift; done; '
                'export CUDA_VISIBLE_DEVICES=-1; exec "$@"',
            )
        command = [sys.executable, '-m', 'experiments.job', f'{folder}/manifest.txt']
        command += ['--out_dir', f'{folder}/runs', '--log_dir', f'{folder}/logs']
        slurm = dict(SLURM_JOB_NAME='ftft', SLURM_JOB_ID='5', SLURM_CONF='conf')
        process = subprocess.Popen(
            [*command, '--script', 'x.sbatch', *options],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            env=self.env(f'{folder}_bin:', GPUS=str(gpus), FREE=str(free), **slurm),
        )
        if signal_at:
            wait_for(f'{folder}/runs/{signal_at}', gpus)
            process.send_signal(signal.SIGUSR1)
        code = process.wait()
        left = glob.glob(f'{folder}/runs/*.claim') + glob.glob(f'{folder}/runs/*.control')
        self.assertEqual([p for p in left if 'of_job_6' not in p], [])
        with open(calls) as f:
            return code, f.read().splitlines()

    # What the job tells Slurm: to queue the next one, and to fit it to the runs that are left.
    NEXT = (
        'sbatch --parsable --job-name=ftft --dependency=singleton '
        '--gpus=4 --nodes=1-4 x.sbatch conf'
    )
    RESIZE = (
        'scontrol update JobId=7 NumNodes=1-{0} TresPerJob=gres:gpu:{0} NumCPUs={1} Comment=max={0}'
    )

    def test_job_shrinks_when_a_gpu_has_no_task(self):
        folder, _ = self.workers(
            'shrink', [task('TiF-V', 12), task('TiF-V', 24, 'epochs=3000', 'patience=3000')], 0
        )
        os.makedirs(f'{folder}/runs')
        for name, writer in (('left_by_a_dead_job', 'job 3 pid 1'), ('of_job_6', 'job 6 pid 1')):
            with open(f'{folder}/runs/{name}.claim', 'w') as f:
                f.write(writer)
        code, calls = self.job('shrink', 2)
        self.assertEqual((code, calls), (0, [self.NEXT, self.RESIZE.format(1, 8)]))
        self.assertEqual(len(glob.glob(f'{folder}/runs/*.json')), 1)
        self.assertEqual(len(glob.glob(f'{folder}/runs/*.last.pt')), 1)
        self.assertTrue(os.path.exists(f'{folder}/runs/of_job_6.claim'))  # job 6 still runs

    def test_second_job_ends_at_closing_time_without_a_successor(self):
        folder, _ = self.workers('second', [task('TiF-V', 12, 'epochs=3000', 'patience=3000')], 0)
        code, calls = self.job('second', 1, '--until', str(time.time() + 120 + 60))
        self.assertEqual((code, calls), (0, []))
        self.assertEqual(
            [len(glob.glob(f'{folder}/runs/*{end}')) for end in ('.last.pt', '.json', '.failed')],
            [1, 0, 0],
        )

    def test_second_job_starts_by_day_if_there_is_room(self):
        # From 8:05 to 18:00 in Los Angeles, in winter and in summer.
        self.assertEqual(job.closing_time(utc(2026, 12, 25, 16, 5)), utc(2026, 12, 26, 2))
        self.assertEqual(job.closing_time(utc(2027, 7, 1, 15, 5)), utc(2027, 7, 2, 1))
        for hour, minute in ((15, 59), (16, 15), (0, 5), (2, 5)):
            self.assertIsNone(job.closing_time(utc(2026, 12, 25, hour, minute)))

        lines = [task('TiF-V', h) for h in (12, 24, 48, 96, 36, 72, 60, 84)]
        folder, _ = self.workers('day', lines, 0)
        os.makedirs(f'{folder}/runs')
        morning = utc(2026, 12, 25, 16, 5)
        args = SimpleNamespace(
            queue=f'{folder}/manifest.txt',
            out_dir=f'{folder}/runs',
            extra_gpus=4,
            script='x.sbatch',
        )

        def start(now=morning, free=8, waiting=0, mine='gres/gpu=4\n'):
            calls = []
            with mock.patch.multiple(
                job,
                free_gpus=lambda _: free,
                gpus_ahead=lambda _: waiting,
                slurm=lambda *c: mine if c[0] == 'squeue' else calls.append(' '.join(c)) or '9',
            ):
                return job.start_extra(args, 'h100', 'ftft', 4, now), calls

        gone = datetime.fromtimestamp(utc(2026, 12, 26, 2, 15)).strftime('%Y-%m-%dT%H:%M:%S')
        yes = (
            'sbatch --parsable --job-name=ftft2 --gpus=4 --nodes=1-4 --time=595 '
            f'--signal=B:USR1@120 --deadline={gone} x.sbatch --until {int(utc(2026, 12, 26, 2))}'
        )
        self.assertEqual(start(), (True, [yes]))
        self.assertEqual(start(now=utc(2026, 12, 25, 9)), (False, []))
        for full in (dict(free=7), dict(waiting=2), dict(mine='gres/gpu=4\ngres/gpu=4\n')):
            self.assertEqual(start(**full), (True, []))  # not today
        for unknown in (dict(free=None), dict(waiting=None), dict(mine=None)):
            self.assertEqual(start(**unknown), (False, []))  # ask again
        open(f'{folder}/EXTRA_OFF', 'w').close()
        self.assertEqual(start(), (False, []))

    def test_job_hands_over_at_the_time_limit(self):
        folder, _ = self.workers(
            'limit', [task('TiF-V', h, 'epochs=300', 'patience=300') for h in (12, 24)], 0
        )
        code, calls = self.job('limit', 2, signal_at='*.last.pt')
        self.assertEqual((code, calls), (0, [self.NEXT, self.RESIZE.format(2, 16)]))
        self.assertEqual(
            glob.glob(f'{folder}/runs/*.json') + glob.glob(f'{folder}/runs/*.failed'), []
        )
        code, calls = self.job('limit', 1)
        self.assertEqual((code, calls), (0, [self.NEXT, 'scancel 7']))
        self.assertEqual(len(glob.glob(f'{folder}/runs/*.json')), 2)
        for path in glob.glob(f'{folder}/logs/*.log'):
            with open(path) as f:
                self.assertIn('[resume] after epoch', f.read())

    def test_job_without_a_finished_run_cancels_the_next(self):
        lines = [f'--model TiF-V --dataset Atec --pred_len {h}' for h in (12, 24, 48, 96)]
        folder, _ = self.workers('broken', lines, 0)
        code, calls = self.job('broken', 1)
        self.assertEqual((code, calls), (1, [self.NEXT, 'scancel 7']))
        self.assertEqual(len(glob.glob(f'{folder}/runs/*.failed')), 3)

    def test_job_reads_the_state_of_the_cluster(self):
        nodes = """node001   mixed       56/136/0/192      gpu:8(S:0-1)    gpu:(null):6(IDX:0,2-6)
node002   mixed       72/120/0/192      gpu:7(S:0-1)    gpu:(null):4(IDX:0-3)
node004   mixed       120/8/0/128       gpu:8(S:0-1)    gpu:(null):5(IDX:0-4)
node006   draining    0/192/0/192       gpu:7(S:0-1)    gpu:(null):0(IDX:N/A)
"""
        pending = """4294763874   DependencyNeverSatisfied   cpu=1,mem=1M,node=1,gres/gpu=4
4294763800   Resources    cpu=16,node=1,billing=16,gres/gpu=2
4294763700   Priority     cpu=16,node=1,billing=16,gres/gpu=4
4294763801   ReqNodeNotAvail, UnavailableNodes:node006   cpu=1,gres/gpu=4
4294763802   Priority     cpu=16,node=1,billing=16
"""

        def slurm(command, *options):
            if command == 'sinfo':
                return nodes
            return '4294763735' if '-j' in options else pending

        with mock.patch.object(job, 'slurm', slurm):
            self.assertEqual(job.free_gpus('h100'), 2 + 3 + 1)  # node004 has cores for one more
            self.assertEqual(job.gpus_ahead('h100', '7'), 2)
            self.assertEqual(job.gpus_ahead('h100'), 2 + 4)
        with mock.patch.object(job, 'slurm', lambda *c: None):
            self.assertIsNone(job.free_gpus('h100'))
            self.assertIsNone(job.gpus_ahead('h100', '7'))

    def test_a_waiting_job_is_fitted_to_the_free_gpus(self):
        folder = f'{self.tmp.name}/fit'
        os.makedirs(folder)
        stub = self.stub(
            'fit_bin',
            squeue='case "$*" in *tres-alloc*) printf "$QUEUE";; *) printf "$JOBS";; esac',
            sinfo='echo "n1 mixed 8/64/0/64 gpu:8(S:0-1) gpu:(null):$((8 - FREE))(IDX:0)"; '
            'echo "n2 draining 0/64/0/64 gpu:8(S:0-1) gpu:(null):0(IDX:N/A)"',
            scontrol='case $1 in -o) echo "JobId=7 TresPerJob=gres:gpu:$HAS A=1";; '
            f'*) echo $* >> {folder}/calls;; esac',
        )
        waits = 'PENDING|7|100|(null)|Resources\n'

        def fit(jobs, free, has=4, waited=0, queue='', mode=()):
            """GPUs that the waiting job is given, or None if it is left alone."""
            since = int(time.time()) - waited
            for name, text in (('calls', ''), ('ftft.waiting', f'7 {since}\n')):
                with open(f'{folder}/{name}', 'w') as f:
                    f.write(text)
            subprocess.run(
                ['bash', f'{ROOT}/scripts/fit.sh', *mode],
                check=False,
                stdout=subprocess.DEVNULL,
                env={
                    'FIT_PATH': f'{stub}:/usr/bin:/bin',
                    'TIF_DDN': folder,
                    'JOBS': jobs,
                    'FREE': str(free),
                    'HAS': str(has),
                    'QUEUE': queue,
                },
            )
            with open(f'{folder}/calls') as f:
                calls = f.read().splitlines()
            if not calls:
                return None
            gpus = int(calls[0].split('gpu:')[1].split()[0])
            shape = f'NumNodes=1-{gpus} TresPerJob=gres:gpu:{gpus} NumCPUs={8 * gpus}'
            self.assertEqual(calls, [f'update JobId=7 {shape}'])
            return gpus

        self.assertIsNone(fit(waits, 5))  # it has what it wants
        # More GPUs are taken at once, fewer only after some minutes.
        self.assertEqual(fit(waits, 5, has=2), 4)
        self.assertIsNone(fit(waits, 3, waited=60))
        self.assertEqual(fit(waits, 3, waited=200), 3)
        self.assertEqual(fit(waits, 0, waited=200), 1)
        self.assertIsNone(fit(waits, 0, waited=200, mode=['plan']))
        self.assertEqual(fit(waits.replace('(null)', 'max=2'), 8), 2)  # only two runs are left
        before = (
            '200 Priority cpu=8,gres/gpu=3\n'
            '50 Priority cpu=8,gres/gpu=4\n'
            '300 Dependency cpu=8,gres/gpu=4\n'
        )
        self.assertEqual(fit(waits, 5, waited=200, queue=before), 2)  # 3 go to the job before it
        # Left alone while a job runs, while it waits for one, and in the first minutes after one.
        both = 'RUNNING|5|100|(null)|None\nPENDING|7|100|(null)|None\n'
        self.assertIsNone(fit(both, 1, waited=200))
        self.assertIsNone(fit('PENDING|7|100|(null)|Dependency\n', 1, waited=200))
        self.assertIsNone(fit('COMPLETING|5|100|(null)|None\n' + waits, 5, has=2))
        self.assertEqual(fit('COMPLETING|5|100|(null)|None\n' + waits, 5, has=2, waited=200), 4)
        self.assertIsNone(fit('', 5, waited=200))
        open(f'{folder}/FIT_OFF', 'w').close()
        self.assertIsNone(fit(waits, 3, waited=200))

    def test_job_knows_when_to_hand_over(self):
        why, hour = job.reason_to_hand_over, 3600
        self.assertIsNone(why(4, 4, 9, 0, 2 * hour, 60 * hour))
        self.assertIn('time limit', why(4, 4, 9, 0, 61 * hour, 11 * hour))
        self.assertIsNone(why(4, 4, 9, 2, 61 * hour, 11 * hour))  # somebody would come first
        self.assertIn('more GPUs', why(2, 4, 3, 0, 2 * hour, 60 * hour))
        self.assertIsNone(why(2, 4, 3, 0, 0.5 * hour, 60 * hour))
        self.assertIsNone(why(2, 4, 2, 0, 2 * hour, 60 * hour))
        self.assertIsNone(why(2, 4, None, None, 2 * hour, 60 * hour))

    def test_parallel_reads_match_numpy(self):
        values = np.random.default_rng(0).random((301, 77), dtype=np.float32)
        for order in 'CF':
            path = f'{self.tmp.name}/{order}.npy'
            np.save(path, np.asarray(values, order=order))
            np.testing.assert_array_equal(read_npy(path, readers=4, chunk=1000), values)


if __name__ == '__main__':
    unittest.main()

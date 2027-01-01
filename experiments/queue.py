"""Run the tasks of a queue file one after another until none is left.

    python -m experiments.queue <queue.txt> --out_dir <runs> --log_dir <logs>

A line of the file holds the arguments of main.py. The file is read again before every run, so tasks
can be added or reordered while workers are busy (replace the file with `mv`, do not edit it in
place). Any number of workers can share it: a worker claims a task by creating `<run>.claim` in
out_dir.

Finished runs are skipped. A failed run leaves `<run>.failed` and is not tried again until that file
is removed. No GPU is held without work: a run that leaves the GPU at 0% for `--idle_limit` seconds
is stopped, tried once more and then counts as failed. A worker ends with 0 when no task is left and
with 1 after three failures in a row.

SIGTERM, or the word "stop" in the file `--control`, stops the current run, which later resumes from
its last epoch, and releases the claim; the worker then exits with 75. experiments/job.py runs one
worker per GPU of a Slurm job.
"""

import argparse
import functools
import os
import shlex
import signal
import subprocess
import sys
import time

from main import config_from, parse_args

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@functools.cache
def run_name(line):
    """Name of the run of one line, or None if main.py would reject it."""
    try:
        return config_from(parse_args(shlex.split(line)))[1]
    except (SystemExit, KeyError, ValueError) as error:
        print(f'[bad line] {line}: {error}', flush=True)
        return None


def claim(path, owner):
    """Create the file `path` with the name of its owner; False if it exists."""
    try:
        with open(path, 'x') as f:
            f.write(owner)
        return True
    except FileExistsError:
        return False


def unfinished(queue, out_dir):
    """(line, run name) of every task that has neither finished nor failed, in order."""
    with open(queue) as f:
        lines = [line.split('#')[0].strip() for line in f]
    named = {}
    for line in filter(None, lines):
        named.setdefault(run_name(line), line)
    # Unlike os.path.exists, a listing never gives an old answer from the NFS cache.
    present = set(os.listdir(out_dir))
    return [
        (line, name)
        for name, line in named.items()
        if name and not present & {f'{name}.json', f'{name}.failed'}
    ]


def next_task(queue, out_dir, owner):
    """Claim the first unfinished task that no other worker has: (arguments, run name)."""
    for line, name in unfinished(queue, out_dir):
        base = os.path.join(out_dir, name)
        if claim(f'{base}.claim', owner):
            # The run may have ended between the two checks.
            if not {f'{name}.json', f'{name}.failed'} & set(os.listdir(out_dir)):
                return shlex.split(line), name
            os.remove(f'{base}.claim')
    return None, None


def gpu_utilization():
    """Percent on the GPU of this worker, or None where there is no GPU to ask."""
    try:
        done = subprocess.run(
            [
                'nvidia-smi',
                '-i',
                os.environ.get('CUDA_VISIBLE_DEVICES', '0'),
                '--query-gpu=utilization.gpu',
                '--format=csv,noheader,nounits',
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return max(int(value) for value in done.stdout.split())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def told_to_stop(control):
    """Whether the control file, if there is one, says stop."""
    if not control:
        return False
    try:
        with open(control) as f:
            return f.read().startswith('stop')
    except OSError:
        return False


def wait(child, idle_limit, control):
    """Exit code of the run and whether it was stopped for leaving the GPU idle."""
    busy = time.time()
    while True:
        try:
            return child.wait(timeout=min(5, idle_limit / 12)), False
        except subprocess.TimeoutExpired:
            if told_to_stop(control):
                os.kill(os.getpid(), signal.SIGTERM)
            elif gpu_utilization() != 0:
                busy = time.time()
            elif time.time() - busy > idle_limit:
                child.kill()
                # A run that cannot be killed ends the worker.
                return child.wait(timeout=60), True


def main():
    """Work through the queue; the exit code says why the worker ended."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('queue')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--log_dir', required=True)
    parser.add_argument('--idle_limit', type=float, default=120)
    parser.add_argument('--control', help='file that tells the worker to stop')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    job, gpu = os.environ.get('SLURM_JOB_ID'), os.environ.get('CUDA_VISIBLE_DEVICES')
    owner = f'job {job} pid {os.getpid()} gpu {gpu}'
    child, stopped, in_a_row = None, False, 0

    def stop(*_):
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    while not stopped and not told_to_stop(args.control) and in_a_row < 3:
        arguments, name = next_task(args.queue, args.out_dir, owner)
        if name is None:
            break
        base = os.path.join(args.out_dir, name)
        print(f'[start] {name}', flush=True)
        with open(os.path.join(args.log_dir, f'{name}.log'), 'a') as log:
            child = subprocess.Popen(
                [sys.executable, 'main.py', *arguments, '--out_dir', args.out_dir],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            if stopped:
                child.terminate()
            code, idle = wait(child, args.idle_limit, args.control)
        # The signal may reach the run before this process.
        stopped = stopped or code == -signal.SIGTERM
        outcome = 'done' if code == 0 else 'stopped' if stopped else 'idle' if idle else 'failed'
        if outcome == 'failed' or outcome == 'idle' and os.path.exists(f'{base}.idle'):
            with open(f'{base}.failed', 'w') as f:
                f.write(f'{owner} {outcome} exit {code}\n')
        elif outcome == 'idle':
            open(f'{base}.idle', 'w').close()
        in_a_row = in_a_row + 1 if outcome in ('failed', 'idle') else 0
        print(f'[{outcome}] {name}', flush=True)
        os.remove(f'{base}.claim')
    sys.exit(75 if stopped or told_to_stop(args.control) else 1 if in_a_row >= 3 else 0)


if __name__ == '__main__':
    main()

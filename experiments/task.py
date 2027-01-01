"""Run one line of the queue file as a task of another dispatcher, which gives it one GPU.

    python -m experiments.task --log_dir <logs> --out_dir <runs> <other arguments of main.py>

Ends with 0 only if the run is finished. A run that fails or leaves the GPU idle (see
experiments/queue.py) is started once more after a pause; the second time, or at once if it diverged
before its first epoch was over, it leaves `<run>.failed` and the task ends with 1. SIGTERM ends the
task with 143 and marks nothing: the same command later resumes after the last epoch.
"""

import argparse
import os
import signal
import subprocess
import sys
import time

from experiments.queue import ROOT, wait
from experiments.runner import Diverged
from main import config_from, parse_args


def main():
    """Run the task; the exit code is that of the process."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--log_dir', required=True)
    parser.add_argument('--idle_limit', type=float, default=120)
    parser.add_argument('--pause', type=float, default=30)
    own, arguments = parser.parse_known_args()
    args = parse_args(arguments)
    name = config_from(args)[1]
    base = os.path.join(args.out_dir, name)
    for folder in (args.out_dir, own.log_dir):
        os.makedirs(folder, exist_ok=True)
    if os.path.exists(f'{base}.failed'):
        os.remove(f'{base}.failed')
    child = None

    def stop(*_):
        if child is None or child.poll() is not None:
            sys.exit(143)
        child.terminate()  # its exit code ends the task below

    signal.signal(signal.SIGTERM, stop)
    for last in (False, True):
        print(f'[start] {name}', flush=True)
        with open(os.path.join(own.log_dir, f'{name}.log'), 'a') as log:
            child = subprocess.Popen(
                [sys.executable, 'main.py', *arguments],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            code, idle = wait(child, own.idle_limit, None)
        if code == -signal.SIGTERM:
            sys.exit(143)
        if code == 0 and os.path.exists(f'{base}.json'):
            print(f'[done] {name}', flush=True)
            return
        outcome = 'idle' if idle else 'diverged' if code == Diverged.EXIT_CODE else 'failed'
        print(f'[{outcome}] {name} exit {code}', flush=True)
        if last or outcome == 'diverged':
            break
        time.sleep(own.pause)
    with open(f'{base}.failed', 'w') as f:
        f.write(f'job {os.environ.get("SLURM_JOB_ID")} {outcome} exit {code}\n')
    sys.exit(1)


if __name__ == '__main__':
    main()

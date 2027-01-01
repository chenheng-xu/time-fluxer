r"""Let several accounts work through one list of runs, each writing only into its own folder.

    TIF_CODE=<checkout> python scripts/pool.py <shared folder> <account> \
        [--one] [--control <file>] [--only <file>]

The shared folder holds

    queue.txt     One line of main.py arguments per run, read again before every run.
    names.txt     The names of these runs, in the same order.
    folders.txt   "<account> <folder with its runs>" per line. A run is finished as soon as one of
                  these folders has its json.
    until         Epoch second at which all workers stop, except those started with --one;
                  until-<account> replaces it for one account.
    claims/       <run>@<n>, the n-th time that somebody took this run. Its owner renews the time
                  stamp and at the end writes done, failed or free into it. A run can be taken if
                  its last claim says free or was not renewed for ten minutes; creating the file
                  <run>@<n+1> decides between two that try.

A run continues from the newest checkpoint in any of the folders. A worker takes runs until none is
left; with --one it ends after one: 0 if finished or nothing to do, 1 if failed, 143 if stopped by
SIGTERM. A run that fails or leaves the GPU idle is started once more, but not if it diverged in its
first epoch. A run may take ten minutes to start: when the file server is slow, starting it again
only costs more time. With --only a worker takes just the runs named in that file: short runs, whose
start leaves a GPU without work, go to such a worker on a GPU that a longer run keeps busy. The
training code is the checkout TIF_CODE, which must belong to the account (git refuses others).
"""

import argparse
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

CODE = os.environ['TIF_CODE']
sys.path.insert(0, CODE)
from experiments.queue import gpu_utilization, run_name, told_to_stop  # noqa: E402

RENEW, STALE = 30, 600  # seconds between renewals of a claim, and until it is void
DIVERGED = 3  # exit code of main.py after a run that diverged in its first epoch


def read(path):
    """Content of a text file."""
    with open(path) as f:
        return f.read()


def wait(child, idle_limit, start_limit, control):
    """Exit code of the run and whether it was stopped for leaving the GPU idle.

    The GPU may be idle for `start_limit` seconds after the start.
    """
    started = busy = time.time()
    while True:
        try:
            return child.wait(timeout=min(5, idle_limit / 12)), False
        except subprocess.TimeoutExpired:
            now = time.time()
            if told_to_stop(control):
                os.kill(os.getpid(), signal.SIGTERM)
            elif gpu_utilization() != 0:
                busy = now
            elif now - busy > idle_limit and now - started > start_limit:
                child.kill()
                # A run that cannot be killed ends the worker.
                return child.wait(timeout=60), True


class Pool:
    """The shared folder as one account sees it."""

    def __init__(self, shared, account, only=None):
        self.only = only
        self.shared, self.claims = shared, os.path.join(shared, 'claims')
        self.folders = dict(
            line.split() for line in read(os.path.join(shared, 'folders.txt')).splitlines()
        )
        self.mine = self.folders[account]
        self.owner = f'running {account} job {os.environ.get("SLURM_JOB_ID")} pid {os.getpid()}'
        self.clock = os.path.join(
            self.claims, f'.clock-{account}-{os.environ.get("SLURM_JOB_ID")}-{os.getpid()}'
        )

    def tasks(self):
        """(name, line) of every run, in the order of the queue."""
        lines = [line.strip() for line in read(os.path.join(self.shared, 'queue.txt')).splitlines()]
        names = read(os.path.join(self.shared, 'names.txt')).split()
        if names != [run_name(line) for line in lines]:
            sys.exit('names.txt does not belong to queue.txt')
        return list(zip(names, lines))

    def last(self, name):
        """Number of the newest claim of a run, 0 without any."""
        return max(
            (
                int(n)
                for run, _, n in (f.rpartition('@') for f in os.listdir(self.claims))
                if run == name
            ),
            default=0,
        )

    def taken(self, path):
        """Whether the claim `path` still holds its run."""
        word = read(path).split()[:1]
        if word in (['done'], ['failed'], ['free']):
            return word != ['free']
        # The clock of the file server is minutes behind the nodes, so its own time stamps count.
        open(self.clock, 'w').close()
        os.utime(self.clock)
        return os.stat(path).st_mtime > os.stat(self.clock).st_mtime - STALE

    def ended(self, name):
        """'done' or 'failed' if a run has ended in any of the folders, else None."""
        present = {
            f
            for folder in self.folders.values()
            if os.path.isdir(folder)
            for f in os.listdir(folder)
        }
        if f'{name}.json' in present:
            return 'done'
        return 'failed' if f'{name}.failed' in present else None

    def take(self):
        """(name, line, claim) of the first run that is open, or None."""
        allowed = self.only and set(read(self.only).split())
        for name, line in self.tasks():
            if allowed is not None and name not in allowed:
                continue
            n = self.last(name)
            if self.ended(name) or n and self.taken(os.path.join(self.claims, f'{name}@{n}')):
                continue
            path = os.path.join(self.claims, f'{name}@{n + 1}')
            try:
                with open(path, 'x') as f:
                    f.write(self.owner)
            except FileExistsError:
                continue
            # The run may have ended between the two checks.
            if not self.ended(name):
                return name, line, path
            self.close(path, self.ended(name))
        return None

    def close(self, path, word):
        """Write how a claim ended."""
        with open(path, 'w') as f:
            f.write(f'{word} {self.owner[8:]}')

    def fetch(self, name):
        """Copy the newest checkpoint of the run into the own folder."""
        found = [os.path.join(folder, f'{name}.last.pt') for folder in self.folders.values()]
        found = [path for path in found if os.path.exists(path)]
        target = os.path.join(self.mine, f'{name}.last.pt')
        source = max(found, key=os.path.getmtime, default=target)
        if source != target:
            shutil.copyfile(source, target + '.copy')
            os.replace(target + '.copy', target)
            print(f'[checkpoint] {source}', flush=True)


def main():
    """Take runs from the pool until there is a reason to end."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('shared')
    parser.add_argument('account')
    parser.add_argument('--one', action='store_true')
    parser.add_argument('--control', help='the word "stop" in this file ends the worker')
    parser.add_argument(
        '--only', help='a file with the names of the runs that this worker may take'
    )
    parser.add_argument('--idle_limit', type=float, default=120)
    parser.add_argument('--start_limit', type=float, default=600)
    parser.add_argument('--pause', type=float, default=30)
    args = parser.parse_args()
    os.umask(0o022)
    pool = Pool(args.shared, args.account, args.only)
    logs = os.path.join(os.path.dirname(pool.mine), 'logs', 'runs')
    os.makedirs(logs, exist_ok=True)
    child, stopped = None, False

    def stop(*_):
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)

    def closing():
        own = os.path.join(pool.shared, f'until-{args.account}')
        return not args.one and time.time() > float(
            read(own if os.path.exists(own) else os.path.join(pool.shared, 'until'))
        )

    def renew(name, path, over):
        """Keep the claim alive; stop when time is up or somebody else has taken the run."""
        while not over.wait(RENEW):
            try:
                os.utime(path)
                if closing() or pool.last(name) > int(path.rpartition('@')[2]):
                    os.kill(os.getpid(), signal.SIGTERM)
            except (OSError, ValueError) as error:
                print(f'[claim] {error}', flush=True)

    def train(name, line):
        nonlocal child
        for last in (False, True):
            with open(os.path.join(logs, f'{name}.log'), 'a') as log:
                child = subprocess.Popen(
                    [sys.executable, 'main.py', *shlex.split(line), '--out_dir', pool.mine],
                    cwd=CODE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                if stopped:
                    child.terminate()
                code, idle = wait(child, args.idle_limit, args.start_limit, args.control)
            if code == 0 and os.path.exists(os.path.join(pool.mine, f'{name}.json')):
                return 'done'
            if stopped or code == -signal.SIGTERM:
                return 'free'
            print(f'[{"idle" if idle else "failed"}] {name} exit {code}', flush=True)
            if last or code == DIVERGED:
                break
            time.sleep(args.pause)
        with open(os.path.join(pool.mine, f'{name}.failed'), 'w') as f:
            f.write(f'{pool.owner[8:]} exit {code}\n')
        return 'failed'

    word, in_a_row = None, 0
    while not (stopped or closing() or told_to_stop(args.control)) and in_a_row < 3:
        found = pool.take()
        if found is None:
            print('[none] no run is open', flush=True)
            break
        name, line, path = found
        print(f'[start] {name}', flush=True)
        over = threading.Event()
        threading.Thread(target=renew, args=(name, path, over), daemon=True).start()
        word = 'free'
        try:
            pool.fetch(name)
            word = train(name, line)
        finally:
            over.set()
            pool.close(path, word)
        print(f'[{word}] {name}', flush=True)
        in_a_row = in_a_row + 1 if word == 'failed' else 0
        stopped = stopped or word == 'free'
        if args.one:
            break
    if os.path.exists(pool.clock):
        os.remove(pool.clock)
    sys.exit((143 if args.one else 0) if stopped else int(word == 'failed'))


if __name__ == '__main__':
    # Every cache stays on the node and goes away with the worker: homes are nearly full, and the
    # login shell of another account may point these variables into folders of its owner.
    with tempfile.TemporaryDirectory(
        prefix='tif_', dir='/tmp', ignore_cleanup_errors=True
    ) as cache:
        for key in (
            'TMPDIR',
            'XDG_CACHE_HOME',
            'TRITON_CACHE_DIR',
            'CUDA_CACHE_PATH',
            'TORCH_HOME',
            'TORCHINDUCTOR_CACHE_DIR',
            'TORCH_EXTENSIONS_DIR',
            'HF_HOME',
            'MPLCONFIGDIR',
        ):
            os.environ[key] = os.path.join(cache, key.lower())
            os.makedirs(os.environ[key])
        main()

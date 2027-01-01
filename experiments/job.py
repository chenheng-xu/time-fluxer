r"""One Slurm job that keeps its GPUs busy with the runs of a queue file and hands over to the next.

    python -m experiments.job <queue.txt> --out_dir <runs> --log_dir <logs> \
        --script scripts/train.sbatch

Starts one worker (experiments/queue.py) per GPU as a job step, on one node or on several. At its
start it also submits the next job of the same name, which waits until this one has ended
(`--dependency=singleton`), so the work goes on without anybody looking. Slurm places a job on one
node if it can and otherwise on as few nodes as possible (`--nodes=1-4 --use-min-nodes`).

The job ends, and the next one resumes its runs from their last epoch,

    - on SIGUSR1, sent by Slurm shortly before the time limit;
    - in its last 12 hours at a moment when no other job is ahead in the queue, so that the GPUs
      are not lost;
    - after its first hour, if it runs with fewer GPUs than it could use and more are free;
    - when a worker finds no task left: no GPU is kept without work.

Before it ends it sets the size of the next job to the GPUs which that can get at once, at most one
per unfinished run; scripts/fit.sh adjusts it further if it has to wait. If workers gave up early
after repeated failures and not a single run was finished, something is broken: the next job is
cancelled.

With `--extra_gpus N` the job also looks around at 8:00 in Los Angeles, midnight in Beijing: if
nobody waits and N more GPUs would leave at least N free, it submits a second job (its own name
followed by 2) with N GPUs that works on the same queue until 18:00, however busy the cluster is by
then. The first job keeps its GPUs all the time. If the second job cannot start within minutes Slurm
removes it. None is started while the file EXTRA_OFF lies next to the queue file.
"""

import argparse
import glob
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from experiments.queue import ROOT, unfinished

CPUS_PER_GPU = 8
ACCOUNT_LIMIT = 8  # GPUs of one user, by the cluster rules
REVIEW, FIRST_HOUR, LAST_HOURS, SOON = 300, 3600, 12 * 3600, 1800  # seconds
ZONE, OPENS, CLOSES = ZoneInfo('America/Los_Angeles'), 8, 18  # hours of the second job


def clean_env():
    """The environment without what describes this job.

    The next job and the steps must not inherit it. The Slurm commands need SLURM_CONF to find the
    cluster.
    """
    return {
        k: v
        for k, v in os.environ.items()
        if k == 'SLURM_CONF' or not k.startswith(('SLURM_', 'SBATCH_', 'SRUN_', 'CUDA_'))
    }


def slurm(*command):
    """Output of a Slurm command, or None if it failed."""
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, env=clean_env(), cwd=ROOT, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f'[slurm] {command[0]}: {error}', flush=True)
        return None
    if done.returncode:
        print(f'[slurm] {" ".join(command)}: {done.stderr.strip()}', flush=True)
        return None
    return done.stdout


def gpu_count(text):
    """GPUs in a Slurm field: gpu:8(S:0-1), gpu:(null):6(IDX:0-5), gres/gpu=4 -> 8, 6, 4."""
    match = re.search(r'gpu(?:[:=]|:[^:,=]+:)(\d+)', text)
    return int(match.group(1)) if match else 0


def free_gpus(partition):
    """GPUs that a new job could get now, or None if unknown.

    Counts only GPUs with enough free cores on their node.
    """
    out = slurm(
        'sinfo',
        '-h',
        '-p',
        partition,
        '-N',
        '-O',
        'NodeList:30,StateLong:30,CPUsState:30,Gres:40,GresUsed:80',
    )
    try:
        total = 0
        for _, state, cpus, gres, used in [line.split() for line in out.splitlines()]:
            # Other states mean drained, down or silent.
            if state in ('idle', 'mixed', 'allocated'):
                total += min(
                    gpu_count(gres) - gpu_count(used), int(cpus.split('/')[1]) // CPUS_PER_GPU
                )
        return total if out else None
    except (AttributeError, IndexError, ValueError):
        return None


def gpus_ahead(partition, job=None):
    """GPUs asked for by the jobs before the waiting `job`, or by all; None if unknown."""
    priority = slurm('squeue', '-h', '-j', job, '-O', 'PriorityLong:30') if job else -1
    out = slurm(
        'squeue',
        '-h',
        '-p',
        partition,
        '-t',
        'PD',
        '-O',
        'PriorityLong:30,Reason:40,tres-alloc:120',
    )
    try:
        waiting = [line.split() for line in out.splitlines()]
        return sum(
            gpu_count(fields[-1])
            for fields in waiting
            if fields[1] in ('Priority', 'Resources', 'None') and int(fields[0]) > int(priority)
        )
    except (AttributeError, IndexError, ValueError, TypeError):
        return None


def owner(path):
    """Job that wrote a claim or control file, or an empty string if the file does not say."""
    if path.endswith('.control'):
        return os.path.basename(path)[: -len('.control')]
    try:
        with open(path) as f:
            return f.read().split()[1]
    except (OSError, IndexError):
        return ''


def closing_time(now):
    """When a second job that starts now has to end; None except just after opening time."""
    local = datetime.fromtimestamp(now, ZONE)
    if local.hour != OPENS or local.minute >= 15:
        return None
    return local.replace(hour=CLOSES, minute=0, second=0, microsecond=0).timestamp()


def start_extra(args, partition, name, gpus, now):
    """Submit the second job if it is time and there is room.

    Returns whether that is settled for today.
    """
    until = closing_time(now)
    if until is None or os.path.exists(os.path.join(os.path.dirname(args.queue), 'EXTRA_OFF')):
        return False
    free, waiting = free_gpus(partition), gpus_ahead(partition)
    mine = slurm('squeue', '-h', '-u', str(os.getuid()), '-t', 'R', '-O', 'tres-alloc:120')
    if free is None or waiting is None or not mine:
        return False
    mine = sum(map(gpu_count, mine.splitlines()))
    extra = min(
        args.extra_gpus, ACCOUNT_LIMIT - mine, len(unfinished(args.queue, args.out_dir)) - gpus
    )
    fits = not waiting and free >= 2 * args.extra_gpus and extra > 0
    print(
        f'[extra] {free} GPUs free, others wait for {waiting}, {mine} in use here: '
        f'{extra if fits else "no"} more',
        flush=True,
    )
    return (
        not fits
        or slurm(
            'sbatch',
            '--parsable',
            f'--job-name={name}2',
            f'--gpus={extra}',
            f'--nodes=1-{extra}',
            f'--time={int(until - now) // 60}',
            '--signal=B:USR1@120',
            f'--deadline={datetime.fromtimestamp(until + 900):%Y-%m-%dT%H:%M:%S}',
            args.script,
            '--until',
            str(int(until)),
        )
        is not None
    )


def reason_to_hand_over(gpus, wanted, could, ahead, age, remaining):
    """Why this job should end now, or None.

    `gpus` are in use, `wanted` could be used, and the next job could get `could` of them now; the
    jobs before it in the queue ask for `ahead`. `age` and `remaining` of this job are in seconds.
    """
    if could is None or ahead:
        return None
    if gpus < min(wanted, could) and age > FIRST_HOUR:
        return f'{could - gpus} more GPUs are free'
    if could >= gpus and remaining < LAST_HOURS:
        return 'near the time limit and nobody is ahead in the queue'
    return None


class Next:
    """The waiting job that takes over."""

    def __init__(self, script, name, gpus):
        self.script, self.name, self.id = script, name, None
        self.submit(gpus)

    def submit(self, gpus):
        """Submit it with this many GPUs."""
        out = slurm(
            'sbatch',
            '--parsable',
            f'--job-name={self.name}',
            '--dependency=singleton',
            f'--gpus={gpus}',
            f'--nodes=1-{gpus}',
            self.script,
        )
        self.id, self.gpus, self.tried = out.strip() if out else None, gpus, time.time()
        print(f'[next] {self.id} with {gpus} GPUs' if out else '[next] not submitted', flush=True)

    def resize(self, gpus, most):
        """Change the request in place, which keeps the place in the queue.

        `most` is for scripts/fit.sh, which looks after the job while it waits.
        """
        if self.id is None:
            self.submit(gpus)
        elif (
            slurm(
                'scontrol',
                'update',
                f'JobId={self.id}',
                f'NumNodes=1-{gpus}',
                f'TresPerJob=gres:gpu:{gpus}',
                f'NumCPUs={CPUS_PER_GPU * gpus}',
                f'Comment=max={most}',
            )
            is not None
        ):
            self.gpus = gpus
            print(f'[next] {self.id} resized to {gpus} GPUs', flush=True)

    def cancel(self):
        """Cancel it, if there is one."""
        if self.id:
            slurm('scancel', self.id)
            print(f'[next] {self.id} cancelled', flush=True)


def main():
    """Run the workers until there is a reason to end."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('queue')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--log_dir', required=True)
    parser.add_argument('--script', required=True, help='the sbatch script of this job')
    parser.add_argument('--max_gpus', type=int, default=4)
    parser.add_argument('--extra_gpus', type=int, default=0, help='GPUs of the second job by day')
    parser.add_argument(
        '--until', type=float, help='this is the second job: end at this time, without a successor'
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    job, name = os.environ['SLURM_JOB_ID'], os.environ['SLURM_JOB_NAME']
    partition = os.environ.get('SLURM_JOB_PARTITION', 'h100')
    start, reason = time.time(), None
    end = float(os.environ.get('SLURM_JOB_END_TIME', start + 3 * 86400))

    def stop(number, _):
        nonlocal reason
        reason = reason or signal.Signals(number).name

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)

    def files(pattern):
        return glob.glob(os.path.join(glob.escape(args.out_dir), pattern))

    def room():
        """GPUs that the next job could get if this one ended now, and the GPUs ahead of it."""
        free, ahead = (
            free_gpus(partition),
            gpus_ahead(partition, following.id) if following.id else None,
        )
        return (None, None) if free is None or ahead is None else (free + gpus - ahead, ahead)

    # Only one job of this name runs at a time. Wait until the last one is really gone; the claims
    # of jobs that are gone are void. An answer of squeue without this job itself is not to be
    # trusted.
    others = None
    for _ in range(12):
        same = (
            slurm('squeue', '-h', '-n', name, '-u', str(os.getuid()), '-t', 'R,CG', '-o', '%A')
            or ''
        ).split()
        alive = (
            slurm('squeue', '-h', '-u', str(os.getuid()), '-t', 'R,CG', '-o', '%A') or ''
        ).split()
        if same == [job] and job in alive:
            others = set(alive) - {job}
            break
        time.sleep(5)
    for path in files('*.claim') + files('*.control') if others is not None else ():
        if owner(path) not in others and (owner(path) or not others):
            os.remove(path)

    gpus = 0
    # The request may have been resized, so ask what the job really has.
    while not gpus and not reason:
        gpus = gpu_count(
            re.sub(
                r'.*AllocTRES=(\S*).*',
                r'\1',
                slurm('scontrol', '-o', 'show', 'job', job) or '',
                flags=re.S,
            )
        )
        time.sleep(0 if gpus else 5)
    before = len(files('*.json'))
    following, asked = None if args.until else Next(args.script, name, args.max_gpus), 0
    control = os.path.join(args.out_dir, f'{job}.control')
    with open(control, 'w') as f:
        f.write('run')
    print(f'[workers] {gpus}, time limit in {(end - start) / 3600:.1f} h', flush=True)
    # srun kills a step soon after a signal, so the workers are told to stop through the control
    # file. A step that cannot start within a minute fails, which ends the job, rather than leave
    # its GPU idle.
    workers = [
        subprocess.Popen(
            [
                'srun',
                f'--jobid={job}',
                '--exact',
                '--nodes=1',
                '--ntasks=1',
                '--gres=gpu:1',
                '--mem=0',
                f'--cpus-per-task={CPUS_PER_GPU}',
                '--immediate=60',
                '--kill-on-bad-exit=0',
                sys.executable,
                '-m',
                'experiments.queue',
                args.queue,
                '--out_dir',
                args.out_dir,
                '--log_dir',
                args.log_dir,
                '--control',
                control,
            ],
            cwd=ROOT,
            env=clean_env(),
            stdin=subprocess.DEVNULL,
        )
        for _ in range(gpus)
    ]
    reviewed = start
    while not reason:
        time.sleep(1)
        ended = [worker.returncode for worker in workers if worker.poll() is not None]
        if ended:
            reason = 'failures' if any(ended) else 'no task left'
        elif args.until:
            if time.time() > args.until - 120:
                reason = 'closing time'
        elif time.time() - reviewed > REVIEW:
            reviewed = time.time()
            if (
                args.extra_gpus
                and reviewed - asked > FIRST_HOUR
                and start_extra(args, partition, name, gpus, reviewed)
            ):
                asked = reviewed
            if following.id is None and time.time() - following.tried > 2 * REVIEW:
                following.submit(args.max_gpus)
            wanted = min(args.max_gpus, len(unfinished(args.queue, args.out_dir)))
            reason = reason or reason_to_hand_over(
                gpus, wanted, *room(), time.time() - start, end - time.time()
            )
    print(f'[stop] {reason}', flush=True)
    with open(control, 'w') as f:
        f.write('stop')
    for worker in workers:
        worker.wait()

    left = len(unfinished(args.queue, args.out_dir))
    broken = reason == 'failures' and len(files('*.json')) == before and time.time() - start < SOON
    print(f'[left] {left} runs', flush=True)
    if following and (not left or broken):
        following.cancel()
    elif following:
        could, _ = room()
        most = min(args.max_gpus, left)
        following.resize(most if could is None else max(1, min(most, could)), most)
    os.remove(control)
    sys.exit(1 if broken else 0)


if __name__ == '__main__':
    main()

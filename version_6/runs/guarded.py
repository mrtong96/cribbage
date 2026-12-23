"""
Run a long job with its memory watched, and kill it before the machine starts thrashing.

**Why this exists.** The first attempt at §4.2e's two-round `moved` test (2026-12-14) ran from
an IDE terminal on ten workers and took the IDE down with it: the solve's parent plus ten sweep
workers pushed the machine into swap, the IDE's own process stalled first, and the run died with
its terminal and left no traceback and no measurement. Nothing had recorded what it used.

So this does two things a bare launch did not:

  * **logs** the job's whole process tree -- resident total, largest process, worker count --
    with the machine's available memory and swap, every `--every` seconds, so the next run
    leaves the figure the last one could not;
  * **kills** the tree when available memory falls under `--floor` GiB or swap use rises past
    `--swap` GiB, which is a run lost by choice and logged, instead of one lost with the desktop.

Launch it detached from any terminal, so an IDE hang cannot take the job and the job cannot take
the IDE:

    nohup nice -n 10 python runs/guarded.py --log runs/x.mem.log -- python tools/fit.py ... \\
        > runs/x.log 2>&1 &
"""
import argparse
import os
import signal
import subprocess
import sys
import time

import psutil

GIB = 1024 ** 3


def tree(root: psutil.Process) -> list:
    """The job and every process under it, skipping ones that exit while being read."""
    try:
        return [root] + root.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def resident(procs) -> tuple:
    """`(total, largest)` resident bytes over `procs`."""
    sizes = []
    for one in procs:
        try:
            sizes.append(one.memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return sum(sizes), max(sizes, default=0)


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('--log', required=True, help='where the memory samples are written')
    ask.add_argument('--every', type=float, default=30.0, help='seconds between samples')
    ask.add_argument('--floor', type=float, default=4.0,
                     help='kill when available memory falls below this many GiB')
    ask.add_argument('--swap', type=float, default=None,
                     help='kill when swap in use rises this many GiB above where it started')
    ask.add_argument('command', nargs=argparse.REMAINDER)
    got = ask.parse_args()
    command = got.command[1:] if got.command[:1] == ['--'] else got.command
    if not command:
        raise SystemExit('give the job after --')

    start_swap = psutil.swap_memory().used
    job = subprocess.Popen(command, start_new_session=True)
    root = psutil.Process(job.pid)
    began, peak, peak_one = time.time(), 0, 0
    with open(got.log, 'a', buffering=1) as log:
        log.write(f'# {time.strftime("%Y-%m-%d %H:%M:%S")} pid {job.pid}: {" ".join(command)}\n')
        log.write(f'# floor {got.floor} GiB available, swap limit '
                  f'{"none" if got.swap is None else f"+{got.swap} GiB"} over '
                  f'{start_swap / GIB:.2f} GiB at start\n')
        log.write('elapsed_s  procs  tree_gib  largest_gib  avail_gib  swap_gib\n')
        while job.poll() is None:
            procs = tree(root)
            total, largest = resident(procs)
            peak, peak_one = max(peak, total), max(peak_one, largest)
            avail, swap = psutil.virtual_memory().available, psutil.swap_memory().used
            log.write(f'{time.time() - began:9.0f}  {len(procs):5d}  {total / GIB:8.2f}  '
                      f'{largest / GIB:11.2f}  {avail / GIB:9.2f}  {swap / GIB:8.2f}\n')
            why = None
            if avail < got.floor * GIB:
                why = f'available memory {avail / GIB:.2f} GiB is under {got.floor} GiB'
            elif got.swap is not None and swap - start_swap > got.swap * GIB:
                why = f'swap grew {(swap - start_swap) / GIB:.2f} GiB, past {got.swap} GiB'
            if why is not None:
                log.write(f'# KILLED at {time.time() - began:.0f}s: {why}\n')
                try:
                    os.killpg(job.pid, signal.SIGTERM)
                    time.sleep(10)
                    if job.poll() is None:
                        os.killpg(job.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
            time.sleep(got.every)
        code = job.wait()
        log.write(f'# exit {code} after {time.time() - began:.0f}s; peak tree {peak / GIB:.2f} '
                  f'GiB, largest single process {peak_one / GIB:.2f} GiB\n')
    return code


if __name__ == '__main__':
    sys.exit(main())

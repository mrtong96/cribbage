"""
How many processes a caller may actually use (DESIGN.md §6.5, §4.5).

**One guard, not one per caller.** version_5 had four modules splitting a table across processes and
each carried its own copy of the same two-line check. All four tested the wrong thing, and because
the wrong answer was *serial* rather than wrong, nothing reported it -- a run was slow instead of
broken, which no test asserts against.

**What they tested, and why it never worked.** The guard was `'__mp_main__' in sys.modules`, on the
reasoning that a spawned child imports the main module under that name before `parent_process()` is
set. But `import multiprocessing` puts `__mp_main__` into `sys.modules` of *every* process, parent
included -- it is inserted on import, not when a child re-imports anything. So the test was true
everywhere and every `workers=N` call ran in one process. version_5 measured it on its boundary
sweep: two workers took 65.1 s for work one worker did in 33.8 s, and a pool driven directly did the
same four shards in 18.3 s.

**What is actually true**, checked rather than reasoned about:

  * inside a worker, after bootstrap, `parent_process()` is set;
  * during a child's re-import of the main module, `parent_process()` is still `None`, but CPython's
    own `spawn._check_not_importing_main` raises at the nested pool. The fork bomb is refused by the
    interpreter, loudly, with a message that names the fix.

So the import-scope hole the old guard aimed at is already closed, and closed better. What a library
still has to handle is a build called from inside worker code, and `parent_process()` is exactly
that test.

**A degraded run says so.** version_5's defect was invisible because falling back to serial is a
legal answer that no assertion catches. Here the fallback warns, so a run that is quietly single
threaded leaves a trace in the output rather than only in the wall clock.
"""
import contextlib
import multiprocessing as mp
import os
import warnings

#: the pools a caller does not know it has. numpy links a threaded BLAS, which sizes its pool to
#: the whole machine **per process**, so N workers ask for N times the machine and the threads
#: spend their time taking it from each other. Each library reads its own name and all of them at
#: import, which is why this is an environment and not a call
THREADS = ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


@contextlib.contextmanager
def one_thread_each():
    """
    Hold the environment a spawned worker should inherit: one BLAS thread apiece.

    **Around the pool's construction and not inside the worker**, because a spawned child reads
    these at its import of numpy, which happens before any code of ours runs in it. The parent's
    own numpy is already imported and is unaffected either way, so this is restored on the way
    out rather than left set.

    A caller that wants the parent capped too states it before importing numpy at all, which is
    what `tools/` does: §4.3k measures the cap worth 1.3x in one process as well, since these
    matvecs are small enough that launching threads for them costs more than they save.
    """
    was = {name: os.environ.get(name) for name in THREADS}
    os.environ.update({name: '1' for name in THREADS})
    try:
        yield
    finally:
        for name, value in was.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def nested() -> bool:
    """Whether this process is already a pool worker, and so must not start a pool of its own."""
    return mp.parent_process() is not None


def decision(workers: int | None) -> tuple:
    """
    `(count, why)` -- how many processes to use and the reason, for a caller that reports.

    Separated from `allowed` so a caller can log the reason without re-deriving it, which is what
    turns a silent serial run into one somebody can see.
    """
    if nested():
        return 1, 'this process is already a pool worker'
    if workers is None:
        return max(1, os.cpu_count() or 1), 'the caller asked for the machine'
    if workers < 2:
        return 1, 'the caller asked for one'
    most = os.cpu_count() or 1
    if workers > most:
        return most, f'the caller asked for {workers} and the machine has {most}'
    return int(workers), 'as asked'


def allowed(workers: int | None = None) -> int:
    """
    How many processes a caller may actually use. **`1` means run here**, which every caller can do.

    Returned as a count rather than a boolean so the call site reads the same either way: ask once,
    then branch on the number, rather than testing `workers` and the nesting separately.

    Warns where it gives back fewer than asked, because that is the case version_5 could not see.
    """
    count, why = decision(workers)
    if workers is not None and workers > 1 and count < workers:
        warnings.warn(f'running on {count} process(es) rather than {workers}: {why}',
                      RuntimeWarning, stacklevel=2)
    return count

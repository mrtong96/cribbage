"""
How many processes a caller may actually use (DESIGN.md §6.5, §6.8).

Four modules build a table by splitting it across processes, and each had its own copy of the same
two-line guard. §6.5 does not make an exception for two lines: all four copies tested the wrong
thing, and because the wrong answer was *serial* rather than *wrong*, nothing reported it.

**What they tested.** A spawned child re-imports the module that started it, so a `build` sitting at
import scope rather than behind `if __name__ == '__main__'` would spawn a fresh pool from every
child, recursively. The guard for that was `'__mp_main__' in sys.modules`, on the reasoning that the
child imports the main module under that name before `parent_process()` is set.

**Why it never worked.** `import multiprocessing` puts `__mp_main__` into `sys.modules` of *every*
process, parent included -- it is inserted when the module is imported, not when a child re-imports
anything. So the test was true everywhere and every `workers=N` call in this codebase ran in one
process. It was measured on the boundary sweep: two workers took 65.1 s for the work one worker did
in 33.8 s, which is exactly serial, and a pool driven directly did the same four shards in 18.3 s.

**What is actually true, checked rather than reasoned about:**

  * inside a worker, after bootstrap -- `parent_process()` is set, `_inheriting` is false;
  * during a child's re-import of the main module -- `parent_process()` is still `None`, but
    CPython's own `spawn._check_not_importing_main` raises `RuntimeError` at the nested pool. The
    fork bomb is refused by the interpreter, loudly, with the message that names the fix.

So the import-scope hole the old guard was aimed at is already closed, and closed better: an error
that says what to do beats a silent serial run. What a library still has to handle is the other
case -- a `build` called from inside worker code -- and `parent_process()` is exactly that test.
"""
from __future__ import annotations

import multiprocessing as mp


def nested() -> bool:
    """Whether this process is already a pool worker, and so must not start a pool of its own."""
    return mp.parent_process() is not None


def allowed(workers: int | None) -> int:
    """
    How many processes a caller may actually use. **`1` means run here**, which every caller can do.

    Returned as a count rather than a boolean so the call site reads the same either way: ask once,
    then branch on the number, rather than testing `workers` and the nesting separately.
    """
    if not workers or workers < 2 or nested():
        return 1
    return int(workers)

"""
How many threads a parallel kernel may take (DESIGN.md §4.6b).

**Eight, so a training run leaves the machine room for other work.** At `STANDARD` eight already
take the resolve from 2.14 s to 0.31 s and fourteen only to 0.24 (`runs/cfr-profile.log`).
`capped` sets it around a call and puts the process's own setting back afterwards.
"""
import contextlib

import numba

THREADS = 8


@contextlib.contextmanager
def capped(most: int = THREADS):
    """Run the block with at most `most` numba threads."""
    was = numba.get_num_threads()
    numba.set_num_threads(max(1, min(was, most)))
    try:
        yield min(was, most)
    finally:
        numba.set_num_threads(was)

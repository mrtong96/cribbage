"""
The pool guard. The failure this is here to prevent is a *silent* one.

`allowed` returning 1 when it should return `workers` costs nothing but wall time, which is exactly
why the previous version of this test -- `'__mp_main__' in sys.modules` -- survived for four
modules: every `workers=N` call ran in one process and nothing reported it. So the test that
matters is that a parent is allowed to use its workers.
"""
from __future__ import annotations

import multiprocessing as mp
import sys

import pytest

from version_5.src.store import parallel


def _allowed(workers):
    return parallel.allowed(workers)


@pytest.mark.parametrize('workers, want', [(None, 1), (0, 1), (1, 1), (2, 2), (14, 14)])
def test_a_parent_may_use_its_workers(workers, want):
    """The regression. A parent is not nested, whatever `import multiprocessing` did to it."""
    assert not parallel.nested()
    assert _allowed(workers) == want


def test_importing_multiprocessing_is_not_evidence_of_nesting():
    """What the old guard actually tested, kept as a test so it cannot come back."""
    assert '__mp_main__' in sys.modules
    assert not parallel.nested()


def test_a_worker_may_not_start_a_pool_of_its_own():
    with mp.get_context().Pool(2) as group:
        assert group.map(_allowed, [4, 4]) == [1, 1]

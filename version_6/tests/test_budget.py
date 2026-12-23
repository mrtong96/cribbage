"""
§4.3e's and §4.3f's terms re-measured against a converged policy (M14, §7).

§7 held that every error figure in those sections would move once a real policy replaced §4.2's
placeholder. Running it says the **sweep size** moved them and the policy did not -- so the thing
this tool had to get right was not the converged arm but the *comparison*: the published figures
came from a 20,000-deal sweep and a converged model's tables come from the 200,000 its alternation
swept, and two arms would have reported one as the other.

So what is pinned here is that the arms stay distinguishable and stay on the published scale.
There is no assertion on the measured values: they are a measurement and live in DESIGN.md, and
`tests/model/test_budget.py` is where the terms themselves carry a ceiling.
"""
import numpy as np
import pytest

from version_6.src.model import discard
from version_6.src.rules.size import STANDARD as S
from version_6.tools import budget
from version_6.tests.model import test_budget as published


@pytest.fixture(scope='module')
def tables():
    """A real `PolicyTables`, swept thinly: these tests read its shape and not its values."""
    room = discard.counting_room(S)
    rng = np.random.default_rng(2)
    deck = np.array(list(range(S.deck)), dtype=np.int64)
    pick = discard.best_show_keeper(S, room)
    return discard.sweep_tables(S, pick, room, [
        tuple(sorted(int(c) for c in rng.choice(deck, S.dealt, replace=False)))
        for _ in range(250)])


def test_two_sweeps_never_collapse_onto_one_name():
    """
    **The regression.** `--wide` at the published sweep once produced two arms both called
    `placeholder-20k`, and a dict keyed by name kept one -- a run reporting three arms where four
    were asked for, with nothing saying which had gone.
    """
    assert budget._sweeps(budget.SMALL) == (budget.SMALL,)
    assert budget._sweeps(budget.WIDE) == (budget.SMALL, budget.WIDE)
    for wide in (budget.SMALL, budget.WIDE, 50_000):
        names = [f'placeholder-{many // 1000}k' for many in budget._sweeps(wide)]
        assert len(names) == len(set(names)), f'{wide} collapses two arms onto one name'


def test_the_arms_are_read_on_the_published_scale():
    """
    The ceilings in `tests/model/test_budget.py` were set at a particular sample, and an arm read
    at a different one is not comparable to the figure it is being recorded beside (§7).
    """
    assert (budget.SEED, budget.HANDS, budget.DRAWS) == \
           (published.SEED, published.HANDS, published.DRAWS)
    assert budget.SMALL == published.SWEEP, 'the published figure came from this sweep'


def test_turning_the_starter_pool_repair_off_changes_that_and_nothing_else(tables):
    """
    §4.3e's defect as it stood before the repair: the opponent's two discards left in the starter
    pool. `_bare` has to isolate it, because the arm is priced off the same draws and a second
    difference would be attributed to the repair.
    """
    got = budget._bare(tables)
    assert np.all(got.tossed == 0)
    assert np.any(tables.tossed != 0), 'the fixture has nothing to zero, so this proves nothing'
    for field in ('cond', 'pair', 'kept', 'keeps'):
        assert getattr(got, field) is getattr(tables, field), f'{field} was not passed through'
    #: `thrown` is derived from `tossed` rather than stored, so zeroing one must move the other
    assert np.all(got.thrown == 0)

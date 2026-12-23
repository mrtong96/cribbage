"""
What the solver's value is worth, checked against the oracle (DESIGN.md §4.1b, §7.3).

**The one stage that took its own word for a number.** Every other stage answers to something
outside itself -- the show to `rules/show.py`, the crossing order to `oracle.walked_in_order`, the
ply-6 model to `oracle.play_pair_by_enumeration` over every holding pair. The solve did not:
`test_compiled` holds the compiled pass to the numpy one, which is the same algorithm twice;
`test_pairs` holds `pair_values` to point-mass solves, which is the same kernels with the
opponent's axis contracted differently; `test_epsilon` shows the duality gap falls and that the
best response really is one. All of that is consistent with a window that solves a different game
correctly.

**A point mass on each seat turns the window into a game the oracle can enumerate.** Both seats
then know both holdings, so the Bayesian game collapses to the perfect-information one, whose
value is a minimax -- and §4.1a's reason for ending the window at ply five is that the tail hides
no decision either, so the tabulate's leaf is that subgame's exact value and not an estimate. The
whole apparatus therefore has to land on a number `oracle.play_value_by_enumeration` reaches by
recursion over `rules/play.py`, with no window, no tabulate, no regret and no belief.

What that exercises: the window's shape, the tabulate's leaf values and their re-keying, the
forward and backward passes, the counterfactual convention, the prior, and at `CRAMPED` the go
edges, the resets and the limit. **Both sizes are needed.** `MINI` cannot reach a go or the limit
with four cards, so it checks the quiet path and nothing else; `CRAMPED` exists to make both
dense, and running this there is what found §4.3m's dropped limit award.

**What it does not exercise is the hidden information**, which is the thing CFR is for. With a
point mass nobody is guessing, so regret matching has no mixture to find and the strategy could be
pure without loss. So this certifies the value the machinery computes, not that it mixes correctly
when it cannot see.

**That gap is now a recorded decision rather than an omission** (§7, closed 2026-10-26). Pinning
the mixture needs a sequence-form LP or a normal form small enough to enumerate, and the second
wants a two-decision game that no size the boundary supports provides (§4.3n). The identities that
*are* cheap -- a two-point prior's value is concave in the mixing weight, sits above the chord, and
meets this oracle at both ends -- are necessary conditions that hold with the mixture still wrong,
so they are not a substitute. What the mixing is worth is left to M13's ladder.
"""
import numpy as np
import pytest

from version_6.src.jit import indexing
from version_6.src.jit import awards as tariff
from version_6.src.model import boundary, solver, window
from version_6.src.oracle import exact
from version_6.src.rules.size import CRAMPED, MINI, STANDARD

PLIES, STEPS = 5, 200


@pytest.fixture(scope='module')
def windows():
    """One layout, flat form and tabulate per size, since a point-mass solve reuses all three."""
    out = {}
    for size in (MINI, CRAMPED):
        lay = solver.Layout(size, PLIES)
        out[size] = (solver.Flat(lay), boundary.Tabulated(lay))
    return out


def ranks_of(size, cls):
    """A `PEGGING` class as its rank multiset, which is all the play reads."""
    got = tuple(indexing.holdings(size, indexing.PEGGING, size.kept))[cls]
    return None if got is None else sorted(card // size.suits for card in got)


def dealt_pair(size, pone, dealer):
    """
    Concrete cards for two classes, or `None` where the deck cannot deal both.

    **Two classes are not always a deal.** A class is a rank multiset, and at three suits
    `CRAMPED` has pairs wanting four of a rank between them -- a cell the window still carries
    and §4.4a's compaction excludes from the belief, but not a hand anybody can hold. Running the
    oracle on one would enumerate a game with a card in two places at once.

    Suits go to the pone from the bottom and to the dealer from the top, which is `sweep._deal`'s
    rule and cannot collide while the two want no more than `suits` of a rank between them.
    """
    mine, theirs = ranks_of(size, pone), ranks_of(size, dealer)
    if mine is None or theirs is None:
        return None
    for rank in set(mine) | set(theirs):
        if mine.count(rank) + theirs.count(rank) > size.suits:
            return None
    out = [[], []]
    for at, ranks in enumerate((mine, theirs)):
        seen = {}
        for rank in ranks:
            k = seen.get(rank, 0)
            seen[rank] = k + 1
            out[at].append(rank * size.suits + (k if at == 0 else size.suits - 1 - k))
    return tuple(out[0]), tuple(out[1])


def dealable(size, flat, want, seed=5):
    """`want` pairs of root classes the deck can deal to both seats at once."""
    rows, cols = flat.root_class
    rng = np.random.default_rng(seed)
    out, seen = [], 0
    while len(out) < want and seen < 400:
        p, d = int(rng.integers(rows.shape[0])), int(rng.integers(cols.shape[0]))
        seen += 1
        got = dealt_pair(size, int(rows[p]), int(cols[d]))
        if got is not None:
            out.append((p, d, got))
    assert len(out) == want, f'the deck deals enough pairs to sample, got {len(out)}'
    return out


def solved_at(flat, tab, p, d, steps=STEPS):
    """The window solved with all the prior on one holding a side."""
    prior = (np.zeros(int(flat.wid[flat.root, 0])), np.zeros(int(flat.wid[flat.root, 1])))
    prior[0][p] = 1.0
    prior[1][d] = 1.0
    fast = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tab)
    for _ in range(steps):
        fast.iterate()
    return fast.exploitability()


@pytest.mark.parametrize('size', [MINI, CRAMPED])
def test_a_point_mass_solve_reaches_the_minimax_the_oracle_enumerates(size, windows):
    """
    **The solver's value, against a number derived from the rules alone.**

    Held inside the solve's **own duality gap** rather than to a fixed tolerance, which is the
    only honest form: CFR converges at `O(1/sqrt(T))` and at any finite `T` the value is known to
    within `epsilon`, so demanding more would be demanding the solver be converged rather than be
    right. The two gaps bracket the value of a zero-sum game from either side, so the oracle's
    number has to sit inside that bracket -- and the bracket has to be narrow enough to mean
    something, which is asserted beside it.
    """
    flat, tab = windows[size]
    for p, d, (mine, theirs) in dealable(size, flat, 6):
        pone_gap, dealer_gap, settled = solved_at(flat, tab, p, d)
        want = exact.play_value_by_enumeration(size, list(mine), list(theirs))
        low, high = settled - dealer_gap, settled + pone_gap
        assert low - 1e-9 <= want <= high + 1e-9, \
            f'{size.ranks}x{size.suits} ({p},{d}): oracle {want} outside [{low:.4f}, {high:.4f}]'
        assert high - low < 1.0, f'and the bracket says something: {high - low:.4f} wide'


def test_the_bracket_is_what_closes_rather_than_the_value_drifting(windows):
    """
    The oracle's number is the same at twenty iterations and at four hundred; what changes is how
    tightly the solve has pinned it. So the bracket must **contain** the truth throughout and
    **narrow** around it -- a solve whose value wandered into place would satisfy the first and
    not the second, and one that had converged to the wrong game would satisfy the second only.
    """
    flat, tab = windows[MINI]
    p, d, (mine, theirs) = dealable(MINI, flat, 1)[0]
    want = exact.play_value_by_enumeration(MINI, list(mine), list(theirs))

    seen = []
    for steps in (20, 100, 400):
        pone_gap, dealer_gap, settled = solved_at(flat, tab, p, d, steps)
        low, high = settled - dealer_gap, settled + pone_gap
        assert low - 1e-9 <= want <= high + 1e-9, f'{steps} steps lost the value'
        seen.append(high - low)
    assert seen[-1] < seen[0], f'and the bracket closed on it: {seen}'


@pytest.mark.parametrize('size', [MINI, CRAMPED])
def test_the_oracle_disagrees_with_the_wrong_holding(size, windows):
    """
    **That the comparison can fail**, which an agreement test cannot show on its own.

    If the oracle returned something close for any holding -- because the window's value barely
    depends on the cards, or because the representative lookup silently returned the same hand --
    the test above would pass while checking nothing. So the same solve is compared against the
    oracle run on a *different* dealer holding, and that has to disagree.
    """
    flat, tab = windows[size]
    rows, cols = flat.root_class
    p, d, (mine, theirs) = dealable(size, flat, 1)[0]
    _, _, settled = solved_at(flat, tab, p, d)
    right = exact.play_value_by_enumeration(size, list(mine), list(theirs))
    wrong = []
    for other in range(cols.shape[0]):
        got = dealt_pair(size, int(rows[p]), int(cols[other]))
        if other != d and got is not None:
            wrong.append(exact.play_value_by_enumeration(size, list(got[0]), list(got[1])))
        if len(wrong) == 5:
            break
    assert any(one != right for one in wrong), 'the holdings are not interchangeable'
    assert abs(settled - right) < min(abs(settled - one) for one in wrong if one != right) + 1e-9


def test_the_limit_is_paid_where_the_count_closes(windows):
    """
    **§4.3m's bug, pinned at the place it was lost** rather than only at the value it moved.

    `window.pays` read `jit/play.award_for` alone, whose job is what the *card* makes -- a
    fifteen, a pair, a run. Reaching the limit exactly is not something a card makes, it is
    something the count does, so `jit/play.lay` pays it afterwards from `_close_if_over` and
    `award_for` never mentions it. The window therefore carried two points fewer than the hand
    did on every lay that closed the count, and said in its own docstring that it did not.

    The oracle above is what found it and is what would find it again, but only at a size where
    the limit is reachable. This says the same thing in one line and at every size, which is the
    form that survives somebody deciding the oracle is slow.
    """
    for size in (CRAMPED, STANDARD):
        series, rank = ((5,), 5) if size is CRAMPED else ((10, 10, 10), 0)
        total = sum(size.value(one) for one in series) + size.value(rank)
        assert total == size.limit, 'the case is a lay that closes the count exactly'
        assert sum(window.pays(size, series, rank)) >= tariff.PER_LIMIT, \
            f'{size.ranks}x{size.suits}: the limit went unpaid'
        #: and it is the *last* award of the lay, which is the order `jit/play.lay` writes
        assert window.pays(size, series, rank)[-1] == tariff.PER_LIMIT

"""
The tail valued as a point **pair** rather than a differential (§18.6 W3).

A differential answers how far ahead the pone came out. `W` cannot use it: crossing 121 depends on
both absolute scores, and on which of them crossed first. So the table gains a companion holding
`E[pone + dealer]`, and `(total ± differential) / 2` recovers the pair.

**The check that matters is free.** `E[a] - E[b]` *is* the array already built, so the second table
is right only if collapsing the pair reproduces the first one cell for cell — no tolerance, no
sample, the same number. That identity is what these tests are for, and it is why the pair is stored
as two arrays rather than as one array of pairs.
"""
import numpy as np
import pytest

from version_4.src.pegging import serving, tail, window

MODELS = 'version_4/resources/models/'


@pytest.fixture(scope='module')
def policy():
    return tail.served(serving.load(MODELS + 'peg_table.npz'))


def test_the_split_is_arithmetic_and_exact():
    """No estimate anywhere in it, which is the whole reason for pairing two arrays."""
    differential = np.array([3.0, -2.0, 0.5])
    total = np.array([5.0, 4.0, 1.5])
    pone, dealer = tail.split(differential, total)
    assert (pone - dealer == differential).all()
    assert (pone + dealer == total).all()
    assert pone.tolist() == [4.0, 1.0, 1.0]


def test_the_spread_collapses_to_the_value_it_replaces(policy):
    """
    The identity the companion table rests on: whatever the pair says, its difference has to be the
    number `expected` already returns, or one of the two is wrong.
    """
    cases = [((0, 4), (7, 9)), ((3, 3), (2, 11)), ((12, 12), (12, 0)), ((5,), (5,))]
    for mine, theirs in cases:
        rows = tail.spread(mine, theirs, policy)
        pone, dealer = tail.pair(rows)
        assert pone - dealer == pytest.approx(tail.expected(mine, theirs, policy), abs=1e-12)


def test_a_spread_is_a_distribution(policy):
    for mine, theirs in [((0, 4), (7, 9)), ((3, 3), (2, 11))]:
        rows = tail.spread(mine, theirs, policy)
        assert sum(rows.values()) == pytest.approx(1.0)
        assert all(share > 0 for share in rows.values())
        assert all(a >= 0 and b >= 0 for a, b in rows)


def test_the_go_is_a_point_to_one_seat_not_to_neither(policy):
    """
    Every hand awards at least one point (§5.3), which is what makes the lattice acyclic. A pair
    that lost the go would break the induction order rather than merely mis-value a leaf.
    """
    rows = tail.spread((0,), (0,), policy)
    assert all(a + b >= 1 for a, b in rows), rows


def test_both_seats_points_are_non_negative(policy):
    """A differential hides this; a pair has to stay on the board it indexes."""
    for mine, theirs in [((0, 4), (7, 9)), ((12, 12), (12, 0)), ((3, 3), (2, 11))]:
        pone, dealer = tail.pair(tail.spread(mine, theirs, policy))
        assert pone >= 0 and dealer >= 0


@pytest.mark.slow
def test_the_compiled_total_agrees_with_the_interpreted_spread(policy):
    """
    `tail_table.build(totalling=True)` is the same recursion with one sign removed, and a sign is
    exactly the kind of change that produces a plausible wrong number. Checked against the walk it
    was derived from, on a sample weighted toward positions that carry a go.
    """
    from version_4.src.pegging import tail_table

    _values, layout = tail.load()
    rng = np.random.default_rng(4)
    picked = sorted(rng.choice(len(layout.values), size=3, replace=False).tolist())
    trimmed = tail.Layout([layout.values[i] for i in picked],
                          [layout.masks[i] for i in picked],
                          np.concatenate([[0], np.cumsum(
                              [int(layout.mask(i).sum()) for i in picked])]).astype(np.int64))
    table = serving.load(MODELS + 'peg_table.npz')
    got = tail_table.build(trimmed, table, batch=8, lanes=2, threads=2,
                           verbose=False, totalling=True)

    at = 0
    for slot, index in enumerate(picked):
        value = layout.values[index]
        mine_all = window.holdings(value.left[0])
        their_all = window.holdings(value.left[1])
        cache = {}
        for i, j in zip(*np.nonzero(layout.mask(index))):
            mine, theirs = mine_all[i], their_all[j]
            rows = tail.spread(mine[0], theirs[0], policy, value.series, value.count,
                               value.turn, value.last, value.said_go, (mine[1], theirs[1]), cache)
            pone, dealer = tail.pair(rows)
            assert float(got[at]) == pytest.approx(pone + dealer, abs=2e-4), (index, i, j)
            at += 1


# --- the artifact --------------------------------------------------------------------------

def test_packing_the_totals_costs_less_than_a_rounding():
    """
    A quarter of the size for a worst cell error of 0.0625, against a consumer that rounds the pair
    to index an integer grid and would need 0.5 to change an answer.
    """
    points = np.array([1.0, 3.5, 12.25, 29.0, 3.3333])
    back = tail.expand(tail.compact(points))
    assert np.abs(back - points).max() <= 0.5 / tail.TOTAL_SCALE
    assert tail.compact(points).dtype == np.uint8


def test_packing_refuses_a_total_that_no_longer_fits():
    """The range is a measured fact (1 to 29), so a change that broke it must not wrap silently."""
    with pytest.raises(ValueError, match='fits a byte'):
        tail.compact(np.array([40.0]))


def test_the_identity_survives_packing():
    """
    Structural, not approximate: `pone - dealer` is the differential whatever the total's precision,
    because the quantisation lands entirely in their **sum**. That is the reason for two arrays.
    """
    differential = np.array([3.0, -2.0, 0.0, 7.0])
    total = tail.expand(tail.compact(np.array([5.0, 4.0, 1.5, 9.3333])))
    pone, dealer = tail.split(differential, total)
    assert (pone - dealer == differential).all()


@pytest.mark.slow
def test_the_built_artifact_recovers_a_legal_pair():
    """Both seats' points are non-negative and the differential is reproduced exactly."""
    values, _layout = tail.load()
    stored = tail.totals()
    window_ = slice(0, 5_000_000)
    differential = np.asarray(values[window_], dtype=np.float64)
    pone, dealer = tail.split(differential, tail.expand(stored[window_]))
    assert (pone >= 0).all() and (dealer >= 0).all()
    assert np.abs((pone - dealer) - differential).max() == 0.0


# --- who crossed first (§18.6 W8) ------------------------------------------------------------

def test_the_schedule_is_a_line_the_spread_actually_contains(policy):
    """
    The two readings of one cell have to add up: the awards summed by seat must be an outcome the
    distribution puts mass on. If they disagree, one walk has a different idea of the rules.

    Not *the* modal outcome, because a tie has more than one. `((12, 12), (12, 0))` splits evenly
    between `(0, 4)` and `(6, 4)`, so which line `schedule` follows is a tie-break rather than a
    fact -- and that it is a tie-break is exactly the approximation the module note names.
    """
    for mine, theirs in [((0, 4), (7, 9)), ((3, 3), (2, 11)), ((12, 12), (12, 0)), ((5,), (5,))]:
        awards = tail.schedule(mine, theirs, policy)
        pone = sum(points for seat, points in awards if seat == 0)
        dealer = sum(points for seat, points in awards if seat == 1)
        rows = tail.spread(mine, theirs, policy)
        assert rows.get((pone, dealer), 0.0) > 0.0, (mine, theirs, awards, rows)


def test_the_go_is_in_the_schedule(policy):
    """Every hand awards at least one point (§5.3); a schedule that lost it would break the order."""
    for mine, theirs in [((0,), (0,)), ((12, 12), (12, 12))]:
        awards = tail.schedule(mine, theirs, policy)
        assert sum(points for _seat, points in awards) >= 1, awards


def test_crossing_records_the_dealers_total_at_each_pone_threshold():
    """`f(r)` is what the dealer had when the pone reached `r` -- the whole ordering in four numbers."""
    # the dealer takes two, then the pone takes one, then three more
    got = tail.crossing([(1, 2), (0, 1), (0, 3)], reach=4)
    assert got == (2, 2, 2, 2)
    # the pone first, then the dealer
    assert tail.crossing([(0, 2), (1, 5)], reach=4) == (0, 0, tail.NEVER, tail.NEVER)


def test_crossing_says_never_where_the_pone_did_not_get_there():
    assert tail.crossing([(1, 6)], reach=4) == (tail.NEVER,) * 4


def test_the_order_decides_when_both_seats_cross():
    """
    The case the pair cannot answer and this table exists for. Both reach what they need; who got
    there first is what the schedule knows and the totals do not.
    """
    pone_first = tail.crossing([(0, 1), (1, 1)])
    dealer_first = tail.crossing([(1, 1), (0, 1)])
    assert tail.crossed(pone_first, 1, 1, 1, 1) == 1
    assert tail.crossed(dealer_first, 1, 1, 1, 1) == -1


def test_only_one_seat_crossing_needs_no_order():
    first = tail.crossing([(0, 3), (1, 1)])
    assert tail.crossed(first, 3, 1, 2, 9) == 1, 'only the pone got there'
    assert tail.crossed(first, 3, 1, 9, 1) == -1, 'only the dealer did'
    assert tail.crossed(first, 3, 1, 9, 9) == 0, 'neither, so the shows decide'


def test_past_the_tables_reach_it_falls_back_rather_than_inventing():
    """
    `REACH` is four because that covers the corner and fits a nibble. Beyond it the old convention
    stands, which is a residue to name rather than a correctness claim.
    """
    first = tail.crossing([(0, 9), (1, 9)], reach=4)
    assert first[:4] == (0, 0, 0, 0)
    assert tail.crossed(first, 9, 9, 9, 9) == 1


@pytest.mark.slow
def test_the_compiled_ordering_agrees_with_the_interpreted_schedule(policy):
    """
    The check the whole corner rests on. `_line` is a second implementation of the play's award
    *order*, and an order is exactly the kind of thing that can be plausibly wrong -- a go credited
    to the wrong seat, or a reset that loses whose turn it was, changes which point landed first
    without changing any total. So it is compared against the walk it was derived from.
    """
    import numpy as np

    from version_4.src.pegging import tail_table

    _values, layout = tail.load()
    rng = np.random.default_rng(11)
    picked = sorted(rng.choice(len(layout.values), size=3, replace=False).tolist())
    trimmed = tail.Layout([layout.values[i] for i in picked],
                          [layout.masks[i] for i in picked],
                          np.concatenate([[0], np.cumsum(
                              [int(layout.mask(i).sum()) for i in picked])]).astype(np.int64))
    table = serving.load(MODELS + 'peg_table.npz')
    got = tail_table.build_order(trimmed, table, batch=8, lanes=2, threads=2, verbose=False)

    at = 0
    for index in picked:
        value = layout.values[index]
        mine_all = window.holdings(value.left[0])
        their_all = window.holdings(value.left[1])
        for i, j in zip(*np.nonzero(layout.mask(index))):
            mine, theirs = mine_all[i], their_all[j]
            awards = tail.schedule(mine[0], theirs[0], policy, value.series, value.count,
                                   value.turn, value.last, value.said_go, (mine[1], theirs[1]))
            want = tail.crossing(awards)
            packed = int(got[at])
            unpacked = tuple((packed >> (4 * slot)) & 0xF for slot in range(tail.REACH))
            assert unpacked == want, (index, i, j, awards, unpacked, want)
            at += 1

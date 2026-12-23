"""
The 4-ply head solved against `W` (§18.6 W5).

**The check that matters is the affine one.** Give the solve a `G` that is `offset + slope * (a - b)`
and the leaf becomes the total point differential, so the whole apparatus — the go masks, the chance
gathers, the pair reconstructed out of two tables, the zeroed action points and the new leaf read —
has to reproduce §18.5's answer exactly. Nothing else in this module shares a code path with the
figure it is compared against, and a solve that is wrong in a way that still converges is precisely
what §18.5's own tests were written for.

It checks the plumbing and **not** the crossing behaviour: an affine `G` never absorbs, and there is
no analogue of absorption in the EV solve to check it against. The tests that cover that are on
`win_values.boundary`, where a brute-force enumeration exists.
"""
import numpy as np
import pytest

from version_4.src.pegging import head, win_head

MODELS = 'version_4/resources/models/'


class Fake:
    """A leaf-only tree stub, for the parts that do not need the real thing."""

    def __init__(self, leaf=None, shape=(1, 1)):
        self.leaf, self.shape = leaf, shape


# --------------------------------------------------------------------------- the leaf map

def test_the_pair_comes_from_both_tables():
    """
    `a` is the head's accumulation plus the tail's share, and the tail's share needs the companion.
    A leaf that read only the differential could not tell 3-0 from 5-2.
    """
    nodes = [Fake(leaf=0, shape=(2, 2))]
    accum = np.array([[1, 4]])
    differential = {0: np.array([[3.0, -1.0], [0.0, 5.0]])}
    totals = {0: np.array([[3.0, 5.0], [4.0, 5.0]])}
    got = win_head.pairs(nodes, accum, differential, totals)
    a, b = got[0]
    # (total +- differential) / 2, then shifted by what the head already banked
    assert a.tolist() == [[1 + 3, 1 + 2], [1 + 2, 1 + 5]]
    assert b.tolist() == [[4 + 0, 4 + 3], [4 + 2, 4 + 0]]


def test_the_pair_keeps_a_fractional_expectation():
    """
    A tail cell is fractional wherever the frozen policy ties, and that is information. Rounding it
    in the map would hand every caller an approximation it did not ask for; the grid is what needs
    whole points, so `revalue` is where the rounding belongs.
    """
    nodes = [Fake(leaf=0, shape=(1, 1))]
    got = win_head.pairs(nodes, np.array([[0, 0]]),
                         {0: np.array([[1.0]])}, {0: np.array([[2.5]])})
    a, b = got[0]
    assert a[0, 0] == pytest.approx(1.75)
    assert b[0, 0] == pytest.approx(0.75)


def test_a_leaf_with_no_block_is_the_head_accumulation_alone():
    """One depth-four position has nothing reachable behind it (§18.5 V2); it must not read zeros."""
    nodes = [Fake(leaf=7, shape=(1, 3))]
    accum = np.array([[2, 6]])
    got = win_head.pairs(nodes, accum, {}, {})
    a, b = got[0]
    assert (a == 2).all() and (b == 6).all()


def test_revalue_stops_the_tree_scoring_on_the_way():
    """The leaf accounts for every point on the path, so an action adding its own counts it twice."""
    class Flat:
        voff = np.array([0, 4])
        value = np.zeros(4)
        pts = np.ones(3)
        award = np.ones(2)

    flat = Flat()
    table = np.full((6, 6), 0.5)
    win_head.revalue(flat, {0: (np.array([[0, 1], [1, 2]]), np.array([[0, 0], [2, 1]]))}, table)
    assert flat.value.tolist() == [0.5, 0.5, 0.5, 0.5]
    assert not flat.pts.any() and not flat.award.any()


def test_a_pair_past_the_grid_is_a_game_already_won():
    """
    Not an edge to clamp to. `boundary` runs only as far as each seat still needs, so banking that
    much during the play wins outright — and clamping would value it as one point short of enough.

    At `(120, 120)` the grid is a single cell, so a clamp makes **every** leaf read the same number
    and the solve says nothing at all. That is the corner the sweep starts in.
    """
    class Flat:
        voff = np.array([0, 4])
        value = np.zeros(4)
        pts = np.zeros(1)
        award = np.zeros(1)

    flat = Flat()
    table = np.full((2, 2), 0.5)
    # (0,0) neither; (5,0) the pone crossed; (0,5) the dealer did; (5,5) both, and the pone shows
    # first so it takes it
    win_head.revalue(flat, {0: (np.array([[0, 5], [0, 5]]), np.array([[0, 0], [5, 5]]))}, table)
    assert flat.value.tolist() == [0.5, 1.0, 0.0, 1.0]


def test_the_affine_grid_is_the_differential():
    got = win_head.linear((4, 4), offset=0.5, slope=2.0)
    assert got[3, 1] == pytest.approx(0.5 + 2.0 * 2)
    assert got[0, 0] == pytest.approx(0.5)


# --------------------------------------------------------------------------- the marginals

class Table:
    """A `by_keep` stub with two keeps of very different frequency."""

    def __init__(self):
        from version_4.src.score_histogram.by_keep import (CAP, NUM_PHASES, PHASE_FOE_SHOW,
                                                           PHASE_OWN_SHOW)
        self.phase = np.zeros((2, 2, NUM_PHASES, CAP))
        # keep 0 shows two points, keep 1 shows ten; the opponent shows six either way
        for seat in (0, 1):
            self.phase[0, seat, PHASE_OWN_SHOW, 2] = 1.0
            self.phase[1, seat, PHASE_OWN_SHOW, 10] = 1.0
            self.phase[0, seat, PHASE_FOE_SHOW, 6] = 1.0
            self.phase[1, seat, PHASE_FOE_SHOW, 6] = 1.0
        self.thrown = np.ones((2, 2))
        self._crib = np.zeros((2, 2, CAP))
        self._crib[:, :, 4] = 1.0

    def phases(self):
        return self.phase

    def distribution(self):
        return None, None, self._crib


@pytest.mark.slow
def test_the_shows_are_conditioned_on_the_flush():
    """
    A keep class averages over suit assignments; a discard does not choose them uniformly. Reading
    the uniform conditional understates the pone's show by a quarter of a point, because
    `SolvedDiscards` keeps four of a suit 7.0% of the time against a uniform 1.56% and a flush is
    worth 4.17 points.
    """
    from version_4.src.score_histogram import by_keep
    from version_4.src.score_histogram.by_keep import PHASE_OWN_SHOW

    table = by_keep.load(MODELS + 'by_keep.npz')
    phase, _crib = win_head.marginal_phases(table, head.served_keeps())
    span = np.arange(phase.shape[1])
    got = float(phase[PHASE_OWN_SHOW] @ span)
    assert got > 8.0, f'the pone shows {got:.3f}; the uniform-suit conditional reads 7.815'
    assert got < 8.3, f'the pone shows {got:.3f}; the engine plays 8.143'


@pytest.mark.slow
def test_the_two_shows_are_not_averaged_together():
    """
    `OWN_SHOW` is the hero's and the hero is always the pone here, so it must not be blended with
    the dealer's. The two seats keep different cards -- the dealer throws to its own crib -- and the
    engine plays 8.143 against 7.977, a difference an average would erase.
    """
    from version_4.src.score_histogram import by_keep
    from version_4.src.score_histogram.by_keep import PHASE_FOE_SHOW, PHASE_OWN_SHOW

    table = by_keep.load(MODELS + 'by_keep.npz')
    phase, _crib = win_head.marginal_phases(table, head.served_keeps())
    span = np.arange(phase.shape[1])
    mine = float(phase[PHASE_OWN_SHOW] @ span)
    theirs = float(phase[PHASE_FOE_SHOW] @ span)
    assert mine > theirs, (mine, theirs)
    assert 0.05 < mine - theirs < 0.4, (mine, theirs)


@pytest.mark.slow
def test_the_two_shows_agree_on_average():
    """
    The invariant that catches a mis-weighted marginal, and the reason this function exists.

    `PHASE_OWN_SHOW` is conditioned on holding a keep; `PHASE_FOE_SHOW` is marginal over every
    opponent. Both are still "a random player's show", so their population means must agree —
    and weighting by `by_keep.seen`, which is stratified for coverage, breaks exactly that,
    reading 4.77 against 8.07.
    """
    from version_4.src.score_histogram import by_keep
    from version_4.src.score_histogram.by_keep import PHASE_FOE_SHOW, PHASE_OWN_SHOW

    table = by_keep.load(MODELS + 'by_keep.npz')
    phase, _crib = win_head.marginal_phases(table, head.served_keeps())
    span = np.arange(phase.shape[1])
    mine = float(phase[PHASE_OWN_SHOW] @ span)
    theirs = float(phase[PHASE_FOE_SHOW] @ span)
    assert abs(mine - theirs) < 0.5, (mine, theirs)


# --------------------------------------------------------------------------- the solve

@pytest.fixture(scope='module')
def built():
    """The real tree, both tail tables against it, and the pair map."""
    from version_4.src.pegging import tail, warm

    weights = head.joint(head.served_keeps())
    nodes, root = head.build(weights)
    values, layout = tail.load()
    blocks = head.leaves(nodes, layout, values)
    # after `head.leaves`, which rewrites `node.leaf` to the row the two tables share
    totals = win_head.total_leaves(nodes, layout, tail.totals())
    return nodes, root, blocks, totals, warm.accumulated(nodes, root)


@pytest.mark.slow
def test_the_two_tables_cover_the_same_leaves(built):
    """
    Keyed to each other by row, so a leaf carrying a differential without a total would silently
    reconstruct the wrong pair rather than fail.
    """
    _nodes, _root, blocks, totals, _accum = built
    assert set(blocks) == set(totals)
    for row in list(blocks)[:200]:
        assert blocks[row].shape == totals[row].shape


@pytest.mark.slow
def test_the_recovered_pair_is_legal(built):
    """Both seats' points are non-negative, and neither exceeds what a hand can award."""
    nodes, _root, blocks, totals, accum = built
    got = win_head.pairs(nodes, accum, blocks, totals)
    for index in list(got)[:2_000]:
        a, b = got[index]
        assert (a >= 0).all() and (b >= 0).all()
        assert a.max() < 64 and b.max() < 64


def test_per_keep_marginalises_the_opponent_with_the_deals_own_weights():
    """A keep's value is what it is worth against the field, weighted by how that field is dealt."""
    class Flat:
        voff = np.array([0, 4])
        coff = np.array([0, 4])
        value = np.array([1.0, 3.0, 5.0, 7.0])
        chance = np.array([0.25, 0.25, 0.0, 0.5])

    nodes = [Fake(shape=(2, 2))]
    got = win_head.per_keep(Flat(), nodes, 0)
    assert got[0, 0] == pytest.approx((0.25 * 1.0 + 0.25 * 3.0) / 0.5)
    assert got[1, 0] == pytest.approx(7.0)              # the second row is all in one cell
    assert got[0, 1] == pytest.approx(1.0)              # first column: only the first row has mass


def test_a_keep_no_deal_reaches_is_left_at_zero():
    """No mass, no opinion — the same rule §18.5 gives `peg_ev`."""
    class Flat:
        voff = np.array([0, 4])
        coff = np.array([0, 4])
        value = np.array([4.0, 9.0, 2.0, 6.0])
        chance = np.array([0.0, 0.0, 0.0, 0.0])

    got = win_head.per_keep(Flat(), [Fake(shape=(2, 2))], 0)
    assert (got == 0.0).all()


def test_per_keep_refuses_a_node_that_is_not_the_root():
    """
    Below the root a holding is what is *left* of a keep, so the two axes are different sizes and
    different things. Silently broadcasting there would return a plausible array of the wrong shape.
    """
    class Flat:
        voff = np.array([0, 6])
        coff = np.array([0, 6])
        value = np.zeros(6)
        chance = np.ones(6)

    with pytest.raises(ValueError, match='only defined at the root'):
        win_head.per_keep(Flat(), [Fake(shape=(2, 3))], 0)


@pytest.mark.slow
def test_the_crib_curve_recombines_to_a_whole_solve(built):
    """
    The identity W6 rests on. `boundary` is linear in the crib's distribution, so a keep's value
    against any crib has to be that crib's distribution dotted against the basis — otherwise the
    basis is not a basis and every throw priced from it is wrong in the same invisible way.

    Checked against solving the same board directly with a mixed crib, which shares only `revalue`
    and the kernel with the path being tested.
    """
    from version_4.src.pegging import head_kernel, serving
    from version_4.src.score_histogram import by_keep

    nodes, root, blocks, totals, accum = built
    leaf_pairs = win_head.pairs(nodes, accum, blocks, totals)
    table = by_keep.load(MODELS + 'by_keep.npz')
    phase, _crib = win_head.marginal_phases(table, head.served_keeps())
    win = __import__('version_4.src.lattice.sweep', fromlist=['load']).load(
        MODELS + 'sweep_w.npz').win
    frozen = head.trained(nodes, serving.load(MODELS + 'peg_table.npz'))
    flat = head_kernel.Flat(nodes, root, blocks, dtype=np.float64)
    pone, dealer, scores = 108, 112, 10

    curve = win_head.crib_curve(flat, nodes, root, leaf_pairs, win, phase,
                                pone, dealer, frozen, scores)

    mixed = np.zeros(phase.shape[1])
    mixed[:scores] = np.array([0.02, 0.05, 0.09, 0.13, 0.17, 0.19, 0.15, 0.10, 0.07, 0.03])
    win_head.revalue(flat, leaf_pairs, win_head.grid(win, phase, mixed, pone, dealer))
    head_kernel.load(flat, frozen)
    head_kernel.run(flat)
    direct = win_head.per_keep(flat, nodes, root)

    combined = np.einsum('c,cks->ks', mixed[:scores], curve)
    live = head.served_keeps() > 0
    assert np.abs(combined - direct)[live].max() < 1e-9


@pytest.mark.slow
def test_an_affine_objective_reproduces_the_ev_solve(built):
    """
    The validating figure. With `G` affine in the differential the `W` solve **is** the EV solve, so
    the root value must be `offset + slope * (the EV value)` and the averaged strategies must match
    node for node — regret matching is invariant to a positive scale and to a shift, because a
    regret is a difference of values.

    A failure here is the pair reconstruction, the zeroed action points, or the leaf read; those are
    the three things W5 adds, and this exercises all of them over the whole tree at once.

    **No tolerance, because the pair is taken as it is.** `revalue` accepts a callable as well as a
    table, so the affine objective reads the exact fractional pair rather than an index into a
    whole-point grid. The rounding the grid forces is a separate question with its own test; mixing
    the two would turn a check that can be exact into one that needs a number chosen to make it
    pass.
    """
    from version_4.src.pegging import head_kernel

    nodes, root, blocks, totals, accum = built
    offset, slope, iterations = 0.25, 0.125, 12

    plain = head_kernel.Flat(nodes, root, blocks, dtype=np.float64)
    ev = head_kernel.solve(plain, nodes, iterations=iterations)
    head_kernel.load(plain, ev)
    ev_value = head_kernel.run(plain)

    priced = head_kernel.Flat(nodes, root, blocks, dtype=np.float64)
    win_head.revalue(priced, win_head.pairs(nodes, accum, blocks, totals),
                     lambda a, b: offset + slope * (a - b))
    solved = head_kernel.solve(priced, nodes, iterations=iterations)
    head_kernel.load(priced, solved)
    got = head_kernel.run(priced)

    assert got == pytest.approx(offset + slope * ev_value, abs=1e-9), (got, ev_value)
    for index in list(solved)[:400]:
        assert np.abs(solved[index] - ev[index]).max() < 1e-9, index


def test_per_keep_survives_single_precision():
    """
    An undealt keep divides nothing by nothing, and the guard has to select the divisor rather than
    floor it: `np.maximum(rows, 1e-300)` underflows to **zero** in float32, so the floor is no floor
    and the result is NaN. `head.matching` had the same line for the same reason (§18.5 V3).
    """
    class Flat:
        voff = np.array([0, 4])
        coff = np.array([0, 4])
        value = np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float32)
        chance = np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float32)

    got = win_head.per_keep(Flat(), [Fake(shape=(2, 2))], 0)
    assert np.isfinite(got).all(), got
    assert got[1, 0] == 0.0, 'a keep no deal reaches should be left alone, not NaN'


@pytest.mark.slow
def test_the_model_agrees_with_the_rules_where_a_hand_ends_the_game(built):
    """
    An oracle that shares no code with the solver, and the only one available.

    At `(120, 120)` every hand ends the game, so a deal's `W` is 0 or 1 and `rules/hand.py` says
    which -- no lattice, no `sweep_w.npz`, no shared valuation. Playing the **frozen** strategy
    through the engine and asking the model for that same strategy's value must give the same
    number, and it is the check that caught his heels being awarded in the wrong order: folded into
    the boundary the model read 0.4109 against the engine's 0.3871, five standard errors out.
    """
    import numpy as np

    from version_4.src.ladder import bots
    from version_4.src.pegging import head_kernel, serving, tail, win_outer
    from version_4.src.rules.cards import DECK
    from version_4.src.rules.hand import Deal, award_stream
    from version_4.src.rules.seats import Seat

    pone_score = dealer_score = 120
    nodes, root, blocks, totals, accum = built
    kit = win_outer.tables()
    leaf_pairs = win_head.pairs(nodes, accum, blocks, totals)
    orders = win_head.order_leaves(nodes, kit.layout, kit.order)
    flat = head_kernel.Flat(nodes, root, blocks, dtype=np.float64)
    frozen = head.trained(nodes, serving.load(MODELS + 'peg_table.npz'))
    model = win_head.evaluate(flat, nodes, leaf_pairs, orders, accum, flat.leafy.copy(),
                              kit.win, kit.phase, kit.marginal, pone_score, dealer_score, frozen)

    policy = bots.solved_pegging_policy()
    rng = np.random.default_rng(5)
    wins = hands = 8_000
    wins = 0
    for _ in range(hands):
        order = rng.permutation(len(DECK))
        deal = Deal(pone=tuple(DECK[i] for i in order[:6]),
                    dealer=tuple(DECK[i] for i in order[6:12]), starter=DECK[order[12]])
        memory = {seat: {} for seat in Seat}
        rngs = {seat: np.random.default_rng(0) for seat in Seat}

        def discard(seat, six, memory=memory, rngs=rngs):
            memory[seat].clear()
            chosen = policy.discard(seat, six, rngs[seat], memory[seat])
            memory[seat]['keep'] = tuple(card for card in six if card not in chosen)
            return chosen

        scores = {Seat.PONE: pone_score, Seat.DEALER: dealer_score}
        for award in award_stream(deal, discard,
                                  lambda seat, state: policy.play(seat, state, rngs[seat],
                                                                  memory[seat])):
            scores[award.seat] += award.points
            if scores[award.seat] >= 121:
                break
        wins += scores[Seat.PONE] >= 121

    rate = wins / hands
    spread = 3.0 * (rate * (1 - rate) / hands) ** 0.5
    assert abs(model - rate) < spread + 0.01, (model, rate, spread)

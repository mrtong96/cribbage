"""
Is the solved tail the right answer *given the belief* (M9, M10, DESIGN.md §4.1)?

The rest of the suite checks the sweep against `model/ply5.py`, and `model/ply5.py` against the
oracle. That chain says the two agree; it does not say either is a best response to the belief it
was handed. These are the properties that do, and each is something the kernel got wrong at some
point while it was being written:

  * **best response** -- the row is the lay that maximises the belief average, not merely *a* lay.
    The first kernel picked an illegal reply because busting the limit scored well.
  * **convexity** -- with the opponent's strategy pinned, the value is a max of linear maps of the
    belief, so it must be convex. This is what breaks if the two belief axes are mixed.
  * **value of information** -- knowing the holding can never be worse than believing a
    distribution over it. This is what breaks if a belief is read but not normalised.
  * **seat symmetry** -- nothing in the pegging rules tells the seats apart except the sign the
    differential is reported in. This is what breaks on a transpose, which `model/boundary.py`
    cannot otherwise detect for a square matrix.

None of this says the belief is *correct*, only that the answer is right for the belief given.
§4.1 is explicit that the model is exact given the belief and not exact outright, and the fixed
point between the two is §7's open question rather than something tested here.
"""
import types

import numpy as np
import pytest

from version_6.src.jit import line as packing
from version_6.src.jit import awards as tariff
from version_6.src.jit import play as kernel
from version_6.src.jit import sweep
from version_6.src.model import belief, boundary, decision, ply5, ply6, window
from version_6.src.rules import cards
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import STANDARD as S
from version_6.src.state.solver import SolverState

ONE, TWO, THREE = sweep.tables_of(S)
RULES = tariff.rules_of(S)
CLASSES = TWO.shape[0]


SMALL = ONE.shape[0]


@pytest.fixture(scope='module')
def built():
    """The leaves where the mover holds two cards and therefore actually chooses."""
    nodes, _ = window.build(S, 5)
    #: the pone to act so the matrix reads mover-by-opponent without a transpose, which keeps the
    #: arguments below about the belief rather than about orientation
    deciding = [i for i in window.leaves(nodes)
                if nodes[i].turn == 0 and S.kept - len(nodes[i].laid[0]) == 2]
    return nodes, deciding, boundary.room_for(S)


def concentrated(rng, n, sharpness=2.0):
    """A belief that concentrates, the way a reach does as a solve sharpens."""
    return rng.dirichlet(np.ones(n) / sharpness) * n


def stranded_at(node) -> np.ndarray:
    """Which mover classes hold no card the count allows. Their rows come from elsewhere."""
    return np.array([not any(kernel.fits(node.count, int(r), RULES) for r in TWO[p])
                     for p in range(CLASSES)])


def oriented(node, got):
    """`values_at` answers pone-by-dealer; here the mover's own frame is what is being argued."""
    return got if node.turn == 0 else got.T


def mirrored(node):
    """
    The same public position with the seats exchanged.

    Synthetic, because the window builds one side of it. Only the fields `model/boundary.py`
    reads are provided, which is the whole public state -- the award prefix included, since the
    objective is formed from it and the seats swap there too. Swapping it means swapping each
    award's seat in place, not reversing the order: the two seats exchange chairs, they do not
    exchange when they scored.
    """
    line = 0
    for seat, points in packing.awards_in(node.line):
        line = packing.extend(line, 1 - seat, (points,))
    assert packing.summed(line) == (node.paid[1], node.paid[0])
    return types.SimpleNamespace(
        series=node.series, count=node.count, turn=1 - node.turn,
        last=node.last if node.last < 0 else 1 - node.last,
        laid=(node.laid[1], node.laid[0]), paid=(node.paid[1], node.paid[0]), line=line,
        shape=(node.shape[1], node.shape[0]), depth=node.depth, leaf=True)


def model_row(node, mine: str, lay: int, weights):
    """Every value of laying `lay` from `mine`, against each opponent class, under `weights`."""
    byhold = {0: np.ones(1)}
    for held, row in enumerate(weights):
        byhold[held] = row
    source = lambda st: belief.over_classes(        # noqa: E731 - one expression, read in place
        st, st.opponent_cards, weights=byhold[st.opponent_cards], name=('w', st.opponent_cards))
    #: three cards remain at a ply-5 leaf, which is the ply-6 model's own domain
    below = ply6.below
    held = cards.hand(mine, S)
    out = np.empty(SMALL)
    for d in range(SMALL):
        theirs = tuple(int(r) * S.suits + (S.suits - 1 - k) for k, r in enumerate(ONE[d].tolist()))
        live = Play.resume(held, theirs, S, laid=node.series, turn=Seat.PONE,
                           last=None if node.last < 0 else (Seat.PONE, Seat.DEALER)[node.last])
        state = SolverState.of(live, (held, theirs), ((), ()), None).project(Seat.PONE)
        card = next(c for c in state.held if c // S.suits == lay)
        out[d] = below(state, card, theirs)
    return out


def test_the_row_is_the_lay_that_maximises_the_belief_average(built):
    """
    **Best response, not merely a response.** Both lays are priced in full and the row has to be
    the better one -- under two different beliefs, because a kernel ignoring the weights would
    still pass with one.
    """
    nodes, square, room = built
    node = next(nodes[i] for i in square if nodes[i].count == 0)
    mover = next(i for i, r in enumerate(TWO.tolist()) if sorted(r) == [4, 5])
    ahead = node.paid[0] - node.paid[1]
    rng = np.random.default_rng(1)
    for w_one in (np.ones(SMALL), concentrated(rng, SMALL)):
        weights = (np.ones(1), w_one, np.ones(CLASSES))
        rows = {lay: model_row(node, '5C 6C', lay, weights) for lay in (4, 5)}
        assert (rows[4] != rows[5]).sum() > 3, 'and the two lays are really different rows'
        mass = w_one / w_one.sum()
        want = max(rows, key=lambda lay: rows[lay] @ mass)
        got = boundary.values_at(S, node, weights, room)[mover]
        assert np.allclose(got, rows[want] + ahead), 'the row is the better lay'
        assert rows[want] @ mass >= rows[4 if want == 5 else 5] @ mass


@pytest.mark.parametrize('lam', [0.25, 0.5, 0.75])
def test_the_value_is_convex_in_the_opponent_belief(built, lam):
    """
    The mover takes a maximum over its lays of a value linear in the belief, and a maximum of
    linear maps is convex.

    **Stranded rows are exempt, and that is a statement about them rather than a tolerance.** A
    mover with no legal card never makes this choice; its row is filled from the derived position,
    where the *other* seat optimises against this same axis, so there the value is concave.
    """
    nodes, square, room = built
    rng = np.random.default_rng(11)
    for index in rng.choice(square, 3, replace=False):
        node = nodes[index]
        free = ~stranded_at(node)
        a, b = concentrated(rng, SMALL), concentrated(rng, SMALL)

        def value(w):
            got = boundary.values_at(S, node, (np.ones(1), w, np.ones(CLASSES)), room)
            return got @ (w / w.sum())

        gap = value((1 - lam) * a + lam * b) - ((1 - lam) * value(a) + lam * value(b))
        assert (gap[free] <= 1e-9).all(), 'a free row must be convex in the belief'


def test_knowing_the_holding_is_never_worse_than_believing_a_spread(built):
    """
    **The value of information is not negative.**

    Against a known holding the mover best-responds to that holding; under a spread it picks one
    lay for every holding at once. So the cell where the opponent really does hold `d` can only be
    worse when the mover was guessing -- for the pone, who maximises.
    """
    nodes, square, room = built
    rng = np.random.default_rng(5)
    for index in rng.choice(square, 2, replace=False):
        node = nodes[index]
        spread = concentrated(rng, SMALL)
        believed = boundary.values_at(S, node, (np.ones(1), spread, np.ones(CLASSES)), room)
        for d in rng.choice(SMALL, 6, replace=False):
            mass = np.zeros(SMALL)
            mass[d] = 1.0
            known = boundary.values_at(S, node, (np.ones(1), mass, np.ones(CLASSES)), room)
            assert (known[:, d] >= believed[:, d] - 1e-9).all(), \
                f'node {index}: believing beat knowing against class {d}'


def test_mirroring_the_seats_negates_the_matrix(built):
    """
    Nothing in the pegging rules tells the seats apart -- only the sign the differential carries.

    **The one invariant that catches a transpose**, and the only one that reaches the sign the
    prefix carries: mirroring swaps what each seat has already been paid, so an objective built
    from the wrong side of `paid` fails here and nowhere else.
    """
    nodes, square, room = built
    rng = np.random.default_rng(5)
    for index in rng.choice(square, 3, replace=False):
        node = nodes[index]
        weights = (np.ones(1), concentrated(rng, SMALL), np.ones(CLASSES))
        got = boundary.values_at(S, node, weights, room)
        flipped = boundary.values_at(S, mirrored(node), weights, room)
        assert np.array_equal(got, -flipped.T), f'node {index} is not its own mirror negated'


def test_the_mirror_is_a_real_position_and_not_a_relabelling(built):
    """
    Guards the test above from passing vacuously: the mirror must actually differ.

    If `mirrored` returned something the kernel treated identically, negation would be checking
    nothing. A matrix that is not antisymmetric to begin with makes the point.
    """
    nodes, square, room = built
    node = nodes[next(i for i in square if nodes[i].count > 0)]
    weights = (np.ones(1), np.ones(SMALL), np.ones(CLASSES))
    got = boundary.values_at(S, node, weights, room)
    assert got.min() < got.max(), 'the matrix is not constant, so negation constrains something'
    assert mirrored(node).turn != node.turn and mirrored(node).last != node.last
    assert mirrored(node).paid == (node.paid[1], node.paid[0]), 'and the prefix swaps with them'

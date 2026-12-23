"""
The objective as a parameter, over a whole hand (DESIGN.md §5.1, §5.6, §4.3).

`board.leaf_for` used to value the *play* and nothing else, and the note that stood here said so.
It now runs all six of §5.3's events: the window's awards and the continuation through
`boundary.of_cell`, then heels, both shows and the crib through `closing.Closing`. So a board-aware
value here is a win probability of the hand, up to the two approximations `closing.py` names --
the suit half of the show, and a starter uniform over what neither seat kept.

**That is what makes the affine check evidence.** An affine `W` of a play-only outcome is
proportional to a play-only EV, so the two agreed exactly while the hand's arithmetic was missing
entirely; the check pinned the plumbing and nothing else. It now compares two solves that enumerate
the same starters, the same shows and the same crib and differ only in the last step, which is why
`board.points_for` exists rather than the EV head reusing `tail.boundary`.

**Two things the completed leaf turned up.** An undealable keep pair -- both seats keeping four
aces -- is a real cell in the head's matrix, and the tail plays it out as six-of-a-kind and returns
totals that cross the target; both leaves now answer "the hand did not happen" instead. And the
head's backward pass *added* each lay's award to the value it carried up, which is right for points
and meaningless for a probability, so `carries` became a parameter and the awards moved into the
leaf -- possible only because a node's key fixes its award history, which `window.awards` checks.
"""
import numpy as np
import pytest

from version_5.src.jit import leaf as leafkernel
from version_5.src.model import board as boardmod
from version_5.src.model import window
from version_5.src.model.closing import dealable
from version_5.src.model.head import Head, holdings_of
from version_5.src.model.tabular import Tabular
from version_5.src.model.tail import Tail
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import MINI, STANDARD

SMALL = MINI
SLOPE, LEVEL = 0.002, 0.5


@pytest.fixture(scope='module')
def tail():
    frozen = Tabular(SMALL)
    frozen.train(40_000, temperature=1.0, seed=1)
    return Tail(frozen)


@pytest.fixture(scope='module')
def lattice():
    return boardmod.Lattice.affine(SMALL, slope=SLOPE, level=LEVEL)


@pytest.fixture(scope='module')
def solves(tail, lattice):
    """
    One EV head and one board-aware head over the same continuation, far from the target.

    **Both leaves enumerate the same hand.** The EV side is `points_for`, not `tail.boundary`: the
    latter values the play alone, and an affine `W` of a whole hand cannot reproduce an EV of part
    of one. Two solves agreeing when they enumerate different events would say nothing at all.

    `float64` on both, because the comparison is between values rather than about them -- at
    `float32` the head's own rounding is larger than the gap being measured.
    """
    ev = Head(SMALL, boardmod.points_for(tail, SMALL), carries=False, dtype=np.float64)
    wr = Head(SMALL, boardmod.leaf_for(lattice, (0, 0), tail, SMALL), carries=False,
              dtype=np.float64)
    ev.solve(200)
    wr.solve(200)
    return ev, wr


# --- §4.3, the relation that cost version_3 seven bugs --------------------------------------------

def test_a_lattice_is_antisymmetric_over_live_boards(lattice):
    """
    `W(h, v, seat) + W(v, h, other(seat)) == 1` -- one position seen from the two sides.

    **Over live boards only.** A board where either seat has reached the target is not a board
    (§3.4), and the corner where both have holds 1 from either side and so sums to 2 -- a fact about
    an unreachable cell, not a broken lattice. Scanning it was this method's first bug.
    """
    assert lattice.antisymmetry() == pytest.approx(0.0, abs=1e-12)


def test_the_decided_edges_are_filled(lattice):
    assert lattice.at(SMALL.target, 3, Seat.PONE) == 1.0
    assert lattice.at(3, SMALL.target, Seat.DEALER) == 0.0


def test_only_the_seat_flips(lattice):
    """
    §5.6's successor moves the scores and the role, never the perspective. Confusing the two is what
    §4.3 records as the source of seven version_3 bugs, so the two live in different functions.
    """
    assert boardmod.successor((10, 20), 7, 3) == (17, 23)
    value = boardmod.winrate(lattice, (10, 20))
    room = leafkernel.ladder_for(SMALL)
    # nobody crosses, so the value is the successor read with the roles swapped
    assert value(7, 3, room) == pytest.approx(lattice.at(17, 23, Seat.DEALER))


def test_a_won_board_is_refused(lattice):
    with pytest.raises(ValueError, match='already a won game'):
        boardmod.winrate(lattice, (SMALL.target, 0))


# --- §5.6, where a point pair is not enough -------------------------------------------------------

def test_a_crossing_is_decided_by_order_and_not_by_totals(lattice):
    """
    **The thing §5.6 calls the most expensive mistake version_4 made.** Two hands with identical
    totals, differing only in *when* the pone got there, must have different winners.
    """
    board = (SMALL.target - 5, SMALL.target - 5)
    value = boardmod.winrate(lattice, board)
    room = leafkernel.ladder_for(SMALL)

    # both reach five; the pone gets there while the dealer still has two
    room[:] = 0
    room[1:6] = [0, 0, 2, 2, 2]
    assert value(5, 5, room) == 1.0

    # the same totals, but the dealer was already home when the pone arrived
    room[1:6] = [0, 2, 5, 5, 5]
    assert value(5, 5, room) == 0.0


def test_the_window_and_the_continuation_compose_into_one_ladder():
    """
    §5.6 spans the whole hand, so the window's order and the tail's have to join -- exactly, and
    without either keeping a sequence.
    """
    room = leafkernel.ladder_for(SMALL)
    first = np.array([0, 1, 1, 4, 4, 0, 0, 0])      # the window: pone reached 4, dealer held 4
    second = np.array([0, 2, 2, 6, 0])              # the tail: pone took 3 more
    boardmod.compose(first, 4, 4, second, room)
    assert room[:5].tolist() == [0, 1, 1, 4, 4], 'below the join it is the window unchanged'
    assert room[5:8].tolist() == [6, 6, 10], 'above it the tail, offset by the dealer total'


# --- the award history the board-aware leaf rests on ----------------------------------------------

@pytest.mark.parametrize('size', [MINI, STANDARD])
def test_a_nodes_key_fixes_what_it_has_scored(size):
    """
    **The precondition for an objective that is not linear in points.** The value cannot carry the
    awards up, so the leaf must know them -- and it only can if reaching a node two ways always
    scored the same. Checked at every node, at both sizes, because `window.awards` raises rather
    than returning a wrong answer if it ever fails.
    """
    nodes, root = window.build(size)
    totals, ladders = window.awards(nodes, root, size)
    assert totals.shape == (len(nodes), 2)
    assert (totals >= 0).all()
    assert ladders.shape[0] == len(nodes)
    # the ladder is non-decreasing over the range the pone actually reached
    for at in range(0, len(nodes), max(1, len(nodes) // 200)):
        got = ladders[at][:totals[at, 0] + 1]
        assert (np.diff(got) >= 0).all() if got.shape[0] > 1 else True


# --- M13's acceptance -----------------------------------------------------------------------------

def test_every_leaf_satisfies_the_affine_map_exactly(solves):
    """
    **M13's acceptance, at the leaf.** Far from the target no hand can cross, so an affine `W` is a
    positive linear function of the differential and every leaf must satisfy `W = LEVEL + SLOPE * d`
    to floating point -- not to a tolerance that would hide a missing term.

    This is the test the old play-only leaf passed vacuously. It passes here over a whole hand,
    including heels, both shows and the undealable cells, because `points_for` enumerates exactly
    what `leaf_for` does.

    Both heads fold the window's awards into the leaf (`carries=False`), so unlike the earlier
    version there is no offset to account for: the leaves agree directly.
    """
    ev, wr = solves
    checked = 0
    for at, node in enumerate(ev.nodes):
        if not node.leaf:
            continue
        assert np.abs(wr.value[at] - (LEVEL + SLOPE * ev.value[at])).max() < 1e-12
        checked += 1
    assert checked > 0


def test_an_affine_lattice_reproduces_the_ev_solve(solves):
    """
    **M13's acceptance after the solve: the root value inverts.**

    Stated about the value and not about the strategies, which is not a weakening -- see the test
    below for why the strategies cannot be compared directly and what that says.
    """
    ev, wr = solves
    assert (wr.average_value() - LEVEL) / SLOPE == pytest.approx(ev.average_value(), abs=1e-4)


def test_the_two_encodings_agree_on_the_root_value_not_on_strategies(tail, lattice):
    """
    Why the acceptance above is about values rather than strategies.

    Regret matching is scale-invariant in exact arithmetic, so an affine `W` should give the same
    strategies as the EV encoding. It need not, because `_strategy` is discontinuous at zero -- the
    property `test_regret_matching_is_discontinuous_at_zero` asserts directly, in the module that
    owns it. A tied action's regret is zero in exact arithmetic and a last-bit residue in practice,
    and the two encodings compute that residue differently.

    **How often it bites is not a fact about the game.** This test used to count the split rows and
    pin the figure at 3.83%; that number is set by the order the contractions are summed in, and it
    went to 0% at this size when `_backward` stopped materialising its options array -- the residues
    moved by 1e-16 where they decide things at 1e-18. What is stable, and all that M13 needs, is
    that both choices are optimal, so the *root value* agrees however the strategies differ.
    """
    ev = Head(SMALL, boardmod.points_for(tail, SMALL), carries=False, dtype=np.float64)
    wr = Head(SMALL, boardmod.leaf_for(lattice, (0, 0), tail, SMALL), carries=False,
              dtype=np.float64)
    ev.solve(60)
    wr.solve(60)

    # the affine lattice is `level + slope * (h - v)`, so a win probability is that affine map of
    # the differential and the two roots must agree once it is undone
    got = (wr.average_value() - LEVEL) / SLOPE
    assert got == pytest.approx(ev.average_value(), abs=0.05), (
        f'the encodings disagree on the root: {got:.4f} against {ev.average_value():.4f}')


def test_an_undealable_keep_pair_is_valued_as_a_hand_that_did_not_happen(solves, lattice):
    """
    A head enumerates keep pairs no deal produces -- 7.0% of the leaf cells at this size -- and the
    continuation plays them out as six-of-a-kind and returns totals that cross the target. Left
    alone that breaks the leaf above, which is how it was found. Both objectives now answer that
    the hand did not happen, and they have to answer it *consistently* or the affine map fails on
    exactly those cells.
    """
    ev, wr = solves
    idle = boardmod.winrate(lattice, (0, 0))(0, 0, np.zeros(2, dtype=np.int64))
    seen = 0
    for at, node in enumerate(ev.nodes):
        if not node.leaf:
            continue
        rows = holdings_of(SMALL, len(node.laid[0]))
        cols = holdings_of(SMALL, len(node.laid[1]))
        for p, mine in enumerate(rows):
            for d, theirs in enumerate(cols):
                pone_keep, dealer_keep = boardmod._keeps_of(node, mine, theirs)
                if dealable(SMALL, pone_keep, dealer_keep):
                    continue
                assert ev.value[at][p, d] == 0.0
                assert wr.value[at][p, d] == pytest.approx(idle)
                seen += 1
    assert seen > 0, 'this size has no undealable pairs, so the test proves nothing'


def test_the_board_matters_near_the_target(tail, lattice, solves):
    """
    The other half of "the objective is a parameter": it has to *matter*. Near the target hands
    cross, so `W` stops being an affine function of the differential and the equality the test above
    asserts has to **fail** -- a board-aware model that matched the EV solve everywhere would be the
    EV model with extra steps (§5.2).

    Stated as a value rather than as a count of differing modes, because the previous version
    counted modes and would have passed on tie-breaking noise alone (see the exact-tie test above).
    """
    ev, _ = solves
    near = Head(SMALL, boardmod.leaf_for(lattice, (SMALL.target - 6, SMALL.target - 6),
                                         tail, SMALL), carries=False, dtype=np.float64)
    near.solve(200)
    predicted = LEVEL + SLOPE * ev.average_value()
    assert abs(near.average_value() - predicted) > 1e-3, (
        'near the target the affine map must break, or crossing is not reaching the objective')


def test_the_board_aware_value_is_a_probability(tail, lattice):
    """A win rate that left `[0, 1]` would mean the awards leaked into it, which is what `carries`
    exists to stop."""
    got = Head(SMALL, boardmod.leaf_for(lattice, (40, 40), tail, SMALL), carries=False)
    got.solve(100)
    assert 0.0 <= got.average_value() <= 1.0
    for at, node in enumerate(got.nodes):
        if got.value[at] is not None:
            assert (got.value[at] >= -1e-6).all() and (got.value[at] <= 1.0 + 1e-6).all()


def test_carrying_awards_into_a_probability_is_what_the_parameter_prevents(tail, lattice):
    """
    Left at its EV default the head would add two pegs to a win probability. That is the mistake
    `carries` names, and it shows up as a value outside `[0, 1]` rather than as an error.
    """
    wrong = Head(SMALL, boardmod.leaf_for(lattice, (40, 40), tail, SMALL))
    wrong.solve(50)
    got = wrong.average_value()
    assert not 0.0 <= got <= 1.0, f'{got} is in range, so the parameter is not doing work'

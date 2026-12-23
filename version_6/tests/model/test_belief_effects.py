"""
What the belief is worth, as decisions rather than as plumbing (M10, DESIGN.md §4.2).

The rest of the suite checks that a belief is carried, folded and keyed correctly. None of it would
fail if the weights were carried faithfully and then **ignored**, or if they moved a value by a
rounding error. These cases are about whether the belief changes what a seat does.

Two kinds, because they fail differently. A **point mass** removes the averaging entirely, so the
answer is whatever the model says against that one holding and can be worked out by hand. A
**structured** belief -- the opponent holds no card worth ten and no five -- is the cribbage fact
that makes leading a five bad, and switching it off should stop the five being bad.

The holdings used are all ten-value cards, which is a hand that really turns up, rather than
something like four aces that would never be dealt and kept.
"""
import numpy as np
import pytest

from version_6.src.jit import sweep
from version_6.src.model import belief, boundary, decision, ply5, ply6, window
from version_6.src.rules import cards
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import STANDARD as S
from version_6.src.state.solver import SolverState

ONE, TWO, THREE = sweep.tables_of(S)
BY_HELD = {1: ONE, 2: TWO, 3: THREE}

#: a five, and every rank worth ten. The ranks that punish a five led into them
TENS = frozenset({4, 9, 10, 11, 12})


def fresh(mine: str, theirs: str):
    """A fresh series -- count zero, nothing laid -- with the pone to lead."""
    pone, dealer = cards.hand(mine, S), cards.hand(theirs, S)
    live = Play.resume(pone, dealer, S, laid=(), turn=Seat.PONE)
    return SolverState.of(live, (pone, dealer), ((), ()), None).project(Seat.PONE)


def spread(**rows):
    """Weight vectors by holding size, filled with ones where a size is not named."""
    out = {0: np.ones(1)}
    for held in (1, 2, 3):
        out[held] = rows.get(f'h{held}', np.ones(BY_HELD[held].shape[0]))
    return out


def without(held: int, banned=TENS) -> np.ndarray:
    """Uniform over the classes of `held` cards holding none of `banned`."""
    out = np.ones(BY_HELD[held].shape[0])
    for at, ranks in enumerate(BY_HELD[held].tolist()):
        if any(int(r) in banned for r in ranks):
            out[at] = 0.0
    return out


def only(held: int, ranks) -> np.ndarray:
    """All the weight on one class, so the average is that class and nothing else."""
    out = np.zeros(BY_HELD[held].shape[0])
    table = BY_HELD[held].tolist()
    out[next(i for i, row in enumerate(table) if sorted(row) == sorted(ranks))] = 1.0
    return out


def policies(byhold):
    source = lambda st: belief.over_classes(        # noqa: E731 - one expression, read in place
        st, st.opponent_cards, weights=byhold[st.opponent_cards], name=('w', st.opponent_cards))
    six = decision.Policy(ply6.below, source)
    return ply5.below_for(six), source


def led(state, byhold) -> dict:
    """What each lead is worth, as `{rank: value}`, under these weights."""
    below, source = policies(byhold)
    return {card // S.suits: value
            for card, value in decision.action_values(state, below, source(state)).items()}


@pytest.mark.parametrize('theirs,ranks', [('KD QD', [12, 11]), ('TD JD', [9, 10]),
                                          ('KD KH', [12, 12])])
def test_a_point_mass_belief_is_the_same_as_knowing_the_holding(theirs, ranks):
    """
    **The averaging is gone, so the answer is the one holding's answer.**

    Checked against evaluating that holding directly. If the weights were being normalised away,
    or a zero-weight class still reached the sum, this is where it would show.
    """
    state = fresh('5C 6C', theirs)
    byhold = spread(h2=only(2, ranks))
    got = led(state, byhold)
    below, _ = policies(spread())
    for card in ply6.by_rank(state.legal(), S):
        want = below(state, card, cards.hand(theirs, S))
        assert got[card // S.suits] == pytest.approx(want, abs=1e-12)


def test_leading_into_a_hand_of_tens_costs_exactly_two_more():
    """
    Worked by hand, which is the point of choosing a holding this plain.

    Pone `5C 6C` leads into a dealer holding two ten-value cards, from a count of nothing:

      * lead the five: 5, ten makes **15** for two, 6 makes 21, ten makes **31** for two -- so the
        dealer takes four and the pone takes none.
      * lead the six: 6, ten makes 16, 5 makes 21, ten makes **31** for two -- the dealer takes two.

    So the five costs exactly two more than the six, and leading the six is right against this hand.
    """
    state = fresh('5C 6C', 'KD QD')
    got = led(state, spread(h2=only(2, [12, 11])))
    assert got[4] == -4.0 and got[5] == -2.0
    assert max(got, key=got.get) == 5, 'the six is led against a hand of tens'


def test_a_belief_holding_no_ten_flips_which_card_is_led():
    """
    **The decision changes, not merely the number.** The whole case for a belief layer.

    Under a deck-wide prior the six leads, because a five led into the field is answered with a ten
    for fifteen. Give the opponent no five and nothing worth ten and that answer disappears: the
    five gains more than a point and becomes the lead.

    The margin on the flip is small -- about 0.03 -- while the five's gain is about 1.24, so a
    failure here is most likely the flip rather than the gain, and the two are asserted apart.
    """
    state = fresh('5C 6C', 'AH 2H')
    wide = led(state, spread())
    narrow = led(state, spread(h1=without(1), h2=without(2)))

    assert max(wide, key=wide.get) == 5, 'the six leads against the whole deck'
    assert max(narrow, key=narrow.get) == 4, 'the five leads when no ten can answer it'
    assert narrow[4] - wide[4] > 1.0, 'and the five gains by more than a point'
    assert wide[4] == pytest.approx(-2.6593, abs=5e-4)
    assert narrow[4] == pytest.approx(-1.4167, abs=5e-4)


def test_the_kernel_makes_the_same_flip_the_model_does():
    """
    The head reads `jit/sweep.py`, not `model/ply5.py`, so the flip has to survive the kernel.

    A leaf's row is one lay's values for every opponent class -- the mover picks once, on the
    belief average, not per cell. So the test is *which* lay's row it is, and that changes with
    the belief exactly as the model says it should.

    Run at the ply-5 seam, where the opponent holds a single card and the belief is over thirteen
    classes rather than ninety-one.
    """
    nodes, _ = window.build(S, 5)
    node = next(nodes[i] for i in window.leaves(nodes)
                if nodes[i].count == 0 and nodes[i].turn == 0
                and S.kept - len(nodes[i].laid[0]) == 2)
    room = boundary.room_for(S)
    mover = next(i for i, r in enumerate(TWO.tolist()) if sorted(r) == [4, 5])
    ahead = node.paid[0] - node.paid[1]

    def against(lay, d, byhold):
        source = lambda st: belief.over_classes(
            st, st.opponent_cards, weights=byhold[st.opponent_cards], name=('w', st.opponent_cards))
        mine = cards.hand('5C 6C', S)
        theirs = (int(ONE[d, 0]) * S.suits + S.suits - 1,)
        live = Play.resume(mine, theirs, S, laid=node.series, turn=Seat.PONE)
        state = SolverState.of(live, (mine, theirs), ((), ()), None).project(Seat.PONE)
        card = next(c for c in state.held if c // S.suits == lay)
        del source
        return ply6.below(state, card, theirs) + ahead

    wide = np.ones(ONE.shape[0])
    narrow = without(1)
    sample = [0, 1, 2, 3, 6, 7, 8]
    for w_one, want in ((wide, 5), (narrow, 4)):
        row = boundary.values_at(S, node, (np.ones(1), w_one, np.ones(TWO.shape[0])), room)[mover]
        other = 4 if want == 5 else 5
        assert all(float(row[d]) == pytest.approx(against(want, d, spread()))
                   for d in sample if w_one[d] > 0)
        assert any(float(row[d]) != pytest.approx(against(other, d, spread()))
                   for d in sample if w_one[d] > 0)

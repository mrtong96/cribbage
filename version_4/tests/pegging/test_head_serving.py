"""
The served opening, and the one thing it must never do (§18.5 V7).

`PlayState.hands` carries both seats, so nothing but discipline stops a pegging policy from reading
the opponent's cards — and one that did would score beautifully while looking correct. The first
test replaces the opponent's hand with a tuple that raises if anything but its length is touched.
That is the line: a card count is public, the cards are not.

The rest check the three fields `head.py` needs that a `PlayState` does not carry: `fresh` and
`said_go`, which are inferred and remembered, and `laid`, which is accumulated and must decline
rather than key on a record it knows is short.
"""
import numpy as np
import pytest

from version_4.src.pegging import head_serving
from version_4.src.rules.cards import RANKS, Card, Suit
from version_4.src.rules.pegging import PlayState
from version_4.src.rules.seats import Seat

HELD = 4


class Guarded(tuple):
    """A hand whose length is public and whose contents are not."""

    def __iter__(self):
        raise AssertionError("the policy read the opponent's cards")

    def __getitem__(self, index):
        raise AssertionError("the policy read the opponent's cards")

    def __contains__(self, item):
        raise AssertionError("the policy read the opponent's cards")


def card(order, suit=0):
    return Card(RANKS[order], tuple(Suit)[suit])


class Table:
    """A served table with an opinion of its own, so a fallback is visible in the numbers."""

    def values(self, seat, state, legal, memory):
        return np.arange(len(legal), dtype=float) + 100.0


@pytest.fixture
def opening():
    class Nothing:
        by_node: dict = {}

        def get(self, key, hand):
            return None

    return head_serving.OpeningPegging(Nothing(), Table())


def _state(mine, theirs, series=(), total=0, turn=Seat.PONE, last=None, guard=False):
    hands = {turn: tuple(mine), turn.other: Guarded(theirs) if guard else tuple(theirs)}
    return PlayState(hands=hands, series=tuple(series), total=total, turn=turn, last_player=last)


def test_it_never_reads_the_opponents_cards(opening):
    """Only `len` of the other hand may be touched, and the guard raises on anything else."""
    mine = [card(0), card(3), card(6), card(9)]
    state = _state(mine, [card(1), card(4), card(7), card(11)], guard=True)
    got = opening.values(Seat.PONE, state, mine, {'keep': tuple(mine)})
    assert len(got) == len(mine)


def test_fresh_is_inferred_from_who_laid_last(opening):
    """
    If it is my turn and I laid the most recent card, the opponent was asked and could not answer,
    so their pass is the latest public event. That needs no memory at all.
    """
    keep = (card(9), card(9, 1), card(0), card(1))
    mine = [card(9, 1), card(0), card(1)]
    state = _state(mine, [card(2), card(3), card(4)], series=[card(9)], total=10,
                   turn=Seat.PONE, last=Seat.PONE)
    memory = {'keep': keep}
    said_go, fresh = opening._flags(Seat.PONE, state, memory)
    assert fresh == 1 and said_go == 1

    later = _state(mine, [card(3), card(4)], series=[card(9), card(2)], total=13,
                   turn=Seat.PONE, last=Seat.DEALER)
    said_go, fresh = opening._flags(Seat.PONE, later, memory)
    assert fresh == 0, 'a lay has happened since the pass'
    assert said_go == 1, 'said_go survives a lay; that is what the trained key was built to see'


def test_a_reset_clears_said_go(opening):
    """It means a pass in *this* series, so closing the series has to forget it."""
    memory = {'said_go': 1}
    state = _state([card(0)], [card(1)], series=(), total=0, turn=Seat.PONE, last=None)
    said_go, fresh = opening._flags(Seat.PONE, state, memory)
    assert said_go == 0 and fresh == 0


def test_lays_are_split_by_the_remembered_keep(opening):
    """Which cards in the series are mine is exactly which of them the keep holds."""
    keep = (card(0), card(3), card(6), card(9))
    mine = [card(3), card(6), card(9)]
    state = _state(mine, [card(1), card(4), card(11)], series=[card(0), card(7)], total=9,
                   turn=Seat.PONE, last=Seat.DEALER)
    laid = opening._laid(Seat.PONE, state, {'keep': keep})
    assert laid == ((0,), (7,)), laid


def test_laid_is_kept_in_play_order_and_not_sorted(opening):
    """
    `head.build` extends a seat's record as `laid[turn] + (rank,)`, so the tree keys play order.
    Sorting here matches every node whose two cards went down ascending and finds *nothing* for the
    rest -- a silent miss on 7.3% of in-window decisions, all of them at ply four.

    Here the pone laid the nine and then the ace. Sorted that reads `(0, 9)`, which is a different
    node, and one no game that played these cards in this order will ever be at.
    """
    keep = (card(9), card(0), card(6), card(11))
    mine = [card(6), card(11)]
    theirs = [card(1), card(2), card(3)]
    state = _state(mine, theirs, series=[card(9), card(4), card(0)], total=21,
                   turn=Seat.PONE, last=Seat.PONE)
    laid = opening._laid(Seat.PONE, state, {'keep': keep})
    assert laid == ((9, 0), (4,)), laid


def test_the_order_survives_a_reset(opening):
    """
    A series that resets takes its cards out of `state.series`, and the ones laid before it still
    come first in the record. Appending only what is not already held is what keeps that true.
    """
    keep = (card(9), card(0), card(6), card(11))
    memory = {'keep': keep}
    early = _state([card(0), card(6), card(11)], [card(1), card(2), card(3)],
                   series=[card(9), card(4)], total=15, turn=Seat.PONE, last=Seat.DEALER)
    assert opening._laid(Seat.PONE, early, memory) == ((9,), (4,))

    # the nine and the four are gone from `state.series`; the ace was laid to open the new one
    later = _state([card(6), card(11)], [card(1), card(2), card(3)], series=[card(0)], total=1,
                   turn=Seat.PONE, last=Seat.PONE)
    assert opening._laid(Seat.PONE, later, memory) == ((9, 0), (4,))
    assert memory['lay_order'] == [card(9), card(4), card(0)], 'the early cards moved'


def test_a_short_record_falls_back_rather_than_guessing(opening):
    """
    Cards laid while this policy sat on a go, then erased by a reset, were never seen. The
    opponent's public card *count* catches it, and the head declines rather than keying on a
    reconstruction it knows is wrong.

    Held **inside** the window on purpose: three cards down, so the head still has something to
    say and declining is a loss rather than the design. The only way to be here is a double go
    closing the series before the fourth card, which is the one case the accumulation cannot see.
    """
    keep = (card(0), card(3), card(6), card(8))
    mine = [card(3), card(6), card(8)]                  # I have laid one
    theirs = [card(5), card(11)]                        # they have laid two; neither was seen
    state = _state(mine, theirs, series=(), total=0, turn=Seat.PONE, last=Seat.DEALER)
    memory = {'keep': keep}
    assert opening._laid(Seat.PONE, state, memory) is None

    before = opening.fallbacks
    got = opening.values(Seat.PONE, state, mine, memory)
    assert opening.fallbacks == before + 1
    assert opening.unrecorded == 1 and opening.outside == 0
    assert got[0] >= 100.0, 'the served table did not answer'


def test_it_declines_past_the_solved_window(opening):
    """Four cards down is the end of the head; after that the served table answers."""
    keep = (card(0), card(3), card(6), card(9))
    mine = [card(6), card(9)]
    theirs = [card(4), card(11)]
    state = _state(mine, theirs, series=[card(0), card(1), card(3), card(2)], total=10,
                   turn=Seat.PONE, last=Seat.DEALER)
    memory = {'keep': keep}
    assert opening._solved(Seat.PONE, state, mine, memory) is None
    assert opening.outside == 1


def test_a_short_record_past_the_window_is_outside_and_not_unrecorded(opening):
    """
    The partition `inside` is computed from, and it has to come from public counts alone.

    A thirty-one cannot reset the series until the window has closed - three cards reach thirty at
    most - so a decision whose record has gone short is nearly always one the head was never going
    to answer. Sizing it off the *reconstruction* files those as `unrecorded`, which reads as the
    accumulation failing when what actually happened is the hand moving past ply four.
    """
    keep = (card(0), card(3), card(6), card(8))
    mine = [card(8)]                                    # three of mine are down
    theirs = [card(5)]                                  # and three of theirs, none of them seen
    state = _state(mine, theirs, series=(), total=0, turn=Seat.PONE, last=Seat.DEALER)
    memory = {'keep': keep}
    assert opening._solved(Seat.PONE, state, mine, memory) is None
    assert opening.outside == 1
    assert opening.unrecorded == 0, 'a short record past ply four is not a reconstruction failure'
    assert opening.inside == 1.0


def test_coverage_reports_what_actually_answered(opening):
    """A ladder result is a test of the solved head only as far as the solved head answered."""
    assert opening.coverage == 1.0
    opening.decisions, opening.fallbacks = 10, 4
    assert opening.coverage == pytest.approx(0.6)


# --- the frozen artifact -------------------------------------------------------------------

def test_a_solved_head_round_trips_through_a_file(tmp_path):
    """The values a rung serves come off disk, so the flattening has to be exact both ways."""
    class Fake:
        def __init__(self, key):
            self._key = key

        def key(self):
            return self._key

    nodes = [Fake((i,)) for i in range(4)]
    average = {0: np.array([[0.25, 0.75], [1.0, 0.0]], dtype=np.float32),
               3: np.array([[0.5, 0.5, 0.0]], dtype=np.float32)}
    path = tmp_path / 'head.npz'
    head_serving.save(path, average, nodes)

    back = head_serving.read(path, nodes)
    assert set(back) == {0, 3}
    for index in back:
        assert back[index].shape == average[index].shape
        assert (back[index] == average[index]).all()


def test_it_refuses_a_head_solved_on_another_tree(tmp_path):
    """
    An `average` is keyed on node *index*, so a renumbered tree does not fail to answer -- it
    answers with another position's strategy, at every node, silently. Nothing downstream could
    notice, so the file has to carry the shape of the tree it was solved on.
    """
    class Fake:
        def __init__(self, key):
            self._key = key

        def key(self):
            return self._key

    path = tmp_path / 'head.npz'
    head_serving.save(path, {0: np.ones((1, 2), dtype=np.float32)}, [Fake((1,)), Fake((2,))])

    with pytest.raises(ValueError, match='different tree'):
        head_serving.read(path, [Fake((1,)), Fake((9,))])

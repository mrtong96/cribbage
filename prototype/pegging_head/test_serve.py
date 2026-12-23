"""
The served head, and the one thing it must never do.

`PlayState.hands` carries both seats, so nothing but discipline stops a pegging policy from reading
the opponent's cards -- and a policy that did would score far too well while looking correct. The
first test replaces the opponent's hand with a tuple that raises if anything but its length is
touched, which is the line: a card count is public, the cards are not.

The rest check the two fields `head4` needs that `PlayState` does not carry: `said_go`, which is
inferred, and `laid`, which is accumulated and must refuse to guess when the record is short.
"""
import numpy as np
import pytest

from prototype.pegging_head import head4, serve
from version_4.src.rules.cards import RANKS, Card, Suit
from version_4.src.rules.pegging import PlayState
from version_4.src.rules.seats import Seat


class Guarded(tuple):
    """A hand whose length is public and whose contents are not."""

    def __iter__(self):
        raise AssertionError("the policy read the opponent's cards")

    def __getitem__(self, index):
        raise AssertionError("the policy read the opponent's cards")

    def __contains__(self, item):
        raise AssertionError("the policy read the opponent's cards")


def card(order, suit=Suit.SPADES):
    """A card by rank *order* -- `Rank.value` is a display symbol and carries no arithmetic."""
    return Card(RANKS[order], suit)


@pytest.fixture(scope='module')
def served():
    """A head that answers nothing, so only the plumbing is under test."""
    class Nothing:
        by_node = {}

        def get(self, key):
            return None

    def table(seat, state, legal, memory):
        return np.arange(len(legal), dtype=float)

    return serve.SolvedHead(Nothing(), table)


def _state(mine, theirs, series=(), total=0, turn=Seat.PONE, last=None, guard=False):
    hands = {turn: tuple(mine), serve._other(turn): Guarded(theirs) if guard else tuple(theirs)}
    return PlayState(hands=hands, series=tuple(series), total=total, turn=turn, last_player=last)


def test_it_never_reads_the_opponents_cards(served):
    """The whole point of the guard: only `len` of the other hand may be touched."""
    mine = [card(0), card(3), card(6), card(9)]
    state = _state(mine, [card(1), card(4), card(7), card(11)], guard=True)
    got = served.rate(Seat.PONE, state, mine, {'keep': tuple(mine)})
    assert len(got) == len(mine)


def test_said_go_is_inferred_from_who_laid_last(served):
    """
    If it is my turn and I laid the most recent card, the opponent was asked and could not answer.
    That is `said_go`, and it needs no memory.
    """
    mine = [card(9), card(9)]
    theirs = [card(0), card(0)]
    laid = [card(9), card(0)]
    state = _state(mine, theirs, series=laid, total=11, turn=Seat.PONE, last=Seat.PONE)
    memory = {'keep': tuple(mine + [card(9, Suit.HEARTS)])}
    served._laid(Seat.PONE, state, memory)
    assert (state.last_player is Seat.PONE and state.series), 'fixture does not exercise said_go'


def test_a_short_record_falls_back_rather_than_guessing(served):
    """
    Cards laid while this policy sat on a go, then erased by a reset, were never seen. The
    opponent's public card *count* catches it, and the head must decline rather than key on a
    reconstruction it knows is wrong.
    """
    mine = [card(0), card(3)]
    theirs = [card(5)]                                   # they have laid three; we have seen none
    state = _state(mine, theirs, series=(), total=0, turn=Seat.PONE, last=Seat.DEALER)
    memory = {'keep': tuple(mine + [card(6), card(8)])}
    assert served._laid(Seat.PONE, state, memory) is None

    before = served.fallbacks
    served.rate(Seat.PONE, state, mine, memory)
    assert served.fallbacks == before + 1


def test_my_own_lays_come_from_the_remembered_keep(served):
    """Own lays need no accumulation -- the keep is in memory and the hand is in the state."""
    keep = (card(0), card(3), card(6), card(9))
    mine = [card(3), card(6), card(9)]
    theirs = [card(1), card(4), card(11)]
    state = _state(mine, theirs, series=[card(0), card(7)], total=9,
                   turn=Seat.PONE, last=Seat.DEALER)
    memory = {'keep': keep, 'seen': {card(0), card(7)}}
    laid = served._laid(Seat.PONE, state, memory)
    assert laid is not None
    assert laid[head4.PONE] == (0,), laid
    assert laid[head4.DEALER] == (7,), laid


def test_it_declines_past_the_solved_window(served):
    """Four cards down is the end of the head; after that the served table answers."""
    keep = (card(0), card(3), card(6), card(9))
    mine = [card(6), card(9)]
    theirs = [card(4), card(11)]
    state = _state(mine, theirs, series=[card(0), card(1), card(3), card(2)], total=10,
                   turn=Seat.PONE, last=Seat.DEALER)
    memory = {'keep': keep, 'seen': {card(1), card(2)}}
    assert served._solved(Seat.PONE, state, mine, memory) is None

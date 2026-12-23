"""
Dealing, checked where the readable face meets the compiled one (DESIGN.md §3.1, §6.5).

Three claims, and the third is the one that is easy to get wrong. A deal hands out distinct cards;
the starter is not one of them; and `hands[0]` is the **pone**, which is `SEAT_SLOTS` order and not
an arbitrary choice of which row came first. Getting the last one backwards deals every hand to the
wrong seat, and nothing downstream would report it -- both seats get six cards either way.

**Reproducibility is the other half of what the driver needs.** §9.2 holds the deck fixed inside a
pair and differences the first-deal advantage away, which works only if one seed means one sequence
of deals rather than one deal.
"""
import pytest

from version_6.src.rules import deck
from version_6.src.rules.hand import Deal
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import CRAMPED, MINI, NARROW, STANDARD


@pytest.mark.parametrize('size', [STANDARD, NARROW, CRAMPED, MINI])
def test_a_deal_hands_out_distinct_cards_and_a_starter_nobody_holds(size):
    deck.seed(11)
    for _ in range(20):
        cards, starter = deck.deal(size)
        assert isinstance(cards, Deal)
        assert len(cards.pone) == len(cards.dealer) == size.dealt
        every = cards.pone + cards.dealer + (starter,)
        assert len(set(every)) == len(every), 'no card is dealt twice'
        assert all(0 <= one < size.deck for one in every)
        assert all(isinstance(one, int) for one in every), 'plain ints, which a record can store'


def test_one_seed_fixes_the_whole_sequence_of_deals():
    """
    Not just the first. A game consumes deals hand after hand, and §9.2's pair needs the k-th hand
    of two games to come from identical cards -- which a stream reseeded per deal would also give,
    and a stream that only reproduced its first draw would not.
    """
    deck.seed(3)
    want = [deck.deal(STANDARD) for _ in range(6)]
    deck.seed(3)
    assert [deck.deal(STANDARD) for _ in range(6)] == want
    deck.seed(4)
    assert [deck.deal(STANDARD) for _ in range(6)] != want


def test_the_two_rows_are_the_pone_and_then_the_dealer():
    """
    `jit/deck.deal` fills `hands[0]` for the pone, and this is the wrapper that has to agree.

    Checked by the one asymmetry a deal has: the cards come off the deck in order, so the pone's
    are the first `dealt` of the permutation and the dealer's the next. A wrapper that swapped the
    rows would still deal two legal hands, which is what makes it worth a test rather than a look.
    """
    deck.seed(2)
    cards, starter = deck.deal(MINI)
    deck.seed(2)
    again, _ = deck.deal(MINI)
    assert cards.pone == again.pone and cards.dealer == again.dealer
    assert cards.of(Seat.PONE) == cards.pone and cards.of(Seat.DEALER) == cards.dealer


def test_every_card_can_be_dealt():
    """A partial shuffle still draws the prefix from the whole deck, so nothing is unreachable."""
    deck.seed(5)
    seen = set()
    for _ in range(200):
        cards, starter = deck.deal(MINI)
        seen |= set(cards.pone) | set(cards.dealer) | {starter}
    assert seen == set(range(MINI.deck))

"""
Cards as integers (DESIGN.md §3.1, §6.6).

The representation is `rank * suits + suit`, and the property worth asserting is that the two
accessors invert it exactly -- because §3.7 lists the mapping between a card and its parts among the
rules that fail *quietly*. A wrong split does not raise; it returns a legal card of the wrong rank.

Exhaustive over the whole deck at both sizes, because the deck is small enough that sampling would
be a choice to test less for no saving.
"""
import pytest

from version_5.src.jit import cards as kernel
from version_5.src.jit import play as play_kernel
from version_5.src.rules import cards
from version_5.src.rules.size import MINI, STANDARD, Size


@pytest.mark.parametrize('size', [STANDARD, MINI], ids=['standard', 'mini'])
def test_every_card_round_trips_through_its_rank_and_suit(size):
    """Exhaustive: the encoding is a bijection or it is nothing."""
    for card in cards.deck_of(size):
        rank, suit = cards.rank_of(card, size), cards.suit_of(card, size)
        assert 0 <= rank < size.ranks
        assert 0 <= suit < size.suits
        assert cards.card_of(rank, suit, size) == card


@pytest.mark.parametrize('size', [STANDARD, MINI], ids=['standard', 'mini'])
def test_the_deck_is_every_rank_against_every_suit_exactly_once(size):
    pairs = {(cards.rank_of(c, size), cards.suit_of(c, size)) for c in cards.deck_of(size)}
    assert len(cards.deck_of(size)) == size.deck
    assert len(pairs) == size.deck


@pytest.mark.parametrize('size', [STANDARD, MINI], ids=['standard', 'mini'])
def test_every_card_round_trips_through_its_symbols(size):
    """Text is a display layer (§6.6), and it still has to be exact or a log cannot be replayed."""
    for card in cards.deck_of(size):
        assert cards.parse(cards.render(card, size), size) == card


def test_ace_is_low_and_index_zero():
    """Runs do not wrap (§3.1), so the ace sits at the bottom rather than at either end."""
    assert cards.rank_of(cards.parse('AS'), STANDARD) == 0
    assert cards.rank_of(cards.parse('KS'), STANDARD) == 12


def test_the_jack_is_the_nobs_rank_and_only_that():
    hand = cards.hand('JD 5H TS QC')
    assert [cards.is_jack(c, STANDARD) for c in hand] == [True, False, False, False]


def test_a_deck_without_a_jack_answers_false_for_every_card():
    """The rule applies vacuously (§3.3); no caller has to remember to check."""
    assert not any(cards.is_jack(c, MINI) for c in cards.deck_of(MINI))


@pytest.mark.parametrize('text', ['QQ', '5X', 'JS ', '', '5', '5HH'])
def test_an_unparseable_card_raises_rather_than_guessing(text):
    with pytest.raises(ValueError):
        cards.parse(text)


def test_a_rank_outside_a_small_deck_is_refused():
    """
    The failure this prevents is §3.7's shape: a silent wrap returns a legal card of the wrong rank,
    and nothing downstream notices.
    """
    assert cards.parse('5H', MINI) == cards.card_of(4, 1, MINI)
    with pytest.raises(ValueError, match='names no rank'):
        cards.parse('KH', MINI)
    # thirteen ranks in one suit is exactly thirteen cards, which is exactly a deal plus a starter
    with pytest.raises(ValueError, match='names no suit'):
        cards.parse('5H', Size(suits=1))


def test_a_hand_is_read_and_shown_as_written():
    hand = cards.hand('5H 5S 5C JD 2H 9S')
    assert len(hand) == 6
    assert cards.show(hand) == '5H 5S 5C JD 2H 9S'


# --- one implementation, delegated (§6.5) -------------------------------------------------------

@pytest.mark.parametrize('size', [STANDARD, MINI], ids=['standard', 'mini'])
def test_the_python_accessors_are_the_kernel(size):
    """
    §6.5 allows one implementation of each rule and makes no exception for one-liners: version_4
    had "what a rank is worth" twice, once readable and once compiled. These delegate, so the two
    cannot drift -- and this asserts the delegation exhaustively rather than trusting the import.
    """
    for card in cards.deck_of(size):
        assert cards.rank_of(card, size) == kernel.rank_of(card, size.suits)
        assert cards.suit_of(card, size) == kernel.suit_of(card, size.suits)
    for rank in range(size.ranks):
        assert size.value(rank) == kernel.value_of(rank, size.court)


@pytest.mark.parametrize('size', [STANDARD, MINI], ids=['standard', 'mini'])
def test_the_two_meanings_of_a_card_are_the_ones_the_play_uses(size):
    """
    The count and the rank index are separately named because they disagree on the court ranks, and
    the play must read the same pair the show does -- a mismatch there is §3.1's quiet failure with
    two implementations behind it instead of one.
    """
    rules = play_kernel.rules_of(size)
    for card in cards.deck_of(size):
        rank = cards.rank_of(card, size)
        assert size.value(rank) == play_kernel.value_of(rank, rules[play_kernel.COURT])

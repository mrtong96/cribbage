"""
What a view may know about the rules, said in one place (DESIGN.md §4.5 rule 5, §4.6b).

**`gui/` may not name `rules/`**, because a view that reads a rule is a second implementation of
cribbage waiting to disagree with the first -- version_3's architectural failure. What a renderer
legitimately needs from below is narrow: how a card is written and read, who sits where, and the
sizes a game can be played at. Those cross here, as names and not as logic, so the ban stays a
check rather than a convention and nothing the view does can score, deal or judge a move.
"""
from version_6.src.rules import cards
from version_6.src.rules.seats import SEAT_SLOTS, Player, Seat, seating, slot_of
from version_6.src.rules.size import CRAMPED, MINI, NARROW, STANDARD

#: the sizes a game can be played at, by the name a command line uses
SIZES = {'standard': STANDARD, 'narrow': NARROW, 'cramped': CRAMPED, 'mini': MINI}

__all__ = ('SEAT_SLOTS', 'SIZES', 'Player', 'Seat', 'seating', 'slot_of', 'name_of', 'read',
           'names_of', 'deck', 'count_of')


def name_of(card: int, size) -> str:
    """A card as a person writes it: rank then suit, `5H`, `TS`."""
    return cards.render(int(card), size)


def names_of(held, size) -> str:
    """Cards as a person writes them, space-separated, in the order given."""
    return ' '.join(name_of(card, size) for card in held)


def read(text: str, size) -> int:
    """A card from how a person writes it. Raises `ValueError` on anything that is not one."""
    return cards.parse(text, size)


def deck(size) -> tuple:
    """Every card of a size, in the encoding's order: what a renderer draws a picture for."""
    return cards.deck_of(size)


def count_of(card: int, size) -> int:
    """What a card adds to the running count, so a view can show the count a lay left."""
    return size.value(cards.ranks_in((int(card),), size)[0])

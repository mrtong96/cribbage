"""
Cards, and the one representation decision the rest of the engine rests on (DESIGN.md §3.1, §6.6).

**A card is an integer, everywhere.** `card = rank * suits + suit`, in `[0, deck)`. §6.6 asks that
the boundary between object keys and array structures be drawn *once, deliberately, rather than per
module*, and this is where it is drawn: the rules engine is inside the kernel path, because scoring
is what the solver spends its time on, so the rules speak integers and arrays and nothing else.

That is a change from version_4, which had a `Card` dataclass in the rules and packed integers in
the kernels -- two representations of the same thing, converted at an unwritten boundary, and a
second scorer that could disagree with the first (§6.5).

**Text is a separate layer and never enters a computation.** `parse` and `render` exist so that a
test, a log or a person can name a card; nothing in the solver calls them. That keeps the display
symbol from being mistaken for arithmetic, which is the other half of the two-meanings problem
`Size.value` guards.

Suits matter only through the flush and his nobs (§3.3). Nothing here orders them, because cribbage
does not, and giving them an order would invent a fact the game lacks.
"""
from __future__ import annotations

from version_5.src.jit import cards as kernel
from version_5.src.rules.size import STANDARD, Size

#: rank symbols for the standard thirteen. A smaller deck uses the first `ranks` of them, which is
#: why `A` sits at index zero: ace is low and runs do not wrap (§3.1).
RANK_SYMBOLS = 'A23456789TJQK'

#: suit symbols, in no meaningful order
SUIT_SYMBOLS = 'SHDC'


def rank_of(card: int, size: Size) -> int:
    """The rank index: the position that matters for pairs and runs, ace low."""
    return int(kernel.rank_of(card, size.suits))


def suit_of(card: int, size: Size) -> int:
    """The suit index: relevant only to the flush and his nobs."""
    return int(kernel.suit_of(card, size.suits))


def card_of(rank: int, suit: int, size: Size) -> int:
    """The card with this rank and suit."""
    return int(kernel.card_of(rank, suit, size.suits))


def deck_of(size: Size) -> list[int]:
    """Every card, once."""
    return list(range(size.deck))


def is_jack(card: int, size: Size) -> bool:
    """
    Whether this card scores his nobs when the starter shares its suit (§3.3).

    A deck with no jack answers `False` for every card rather than for none, which is the rule
    applying vacuously. `size.jack is None` is checked here so that no caller has to remember to.
    """
    return size.jack is not None and rank_of(card, size) == size.jack


def parse(text: str, size: Size = None) -> int:
    """
    One card from its symbols, for tests and logs. Never called by a solver.

    Raises rather than guessing: a symbol outside the deck's ranks is a mistake in the caller, and a
    silent wrap would produce a legal card of the wrong rank -- the failure shape §3.7 lists.
    """
    size = STANDARD if size is None else size
    if len(text) != 2:
        raise ValueError(f'{text!r} is not a rank symbol followed by a suit symbol')
    rank = RANK_SYMBOLS.find(text[0].upper())
    suit = SUIT_SYMBOLS.find(text[1].upper())
    if not 0 <= rank < size.ranks:
        raise ValueError(f'{text!r} names no rank of a {size.ranks}-rank deck')
    if not 0 <= suit < size.suits:
        raise ValueError(f'{text!r} names no suit of a {size.suits}-suit deck')
    return card_of(rank, suit, size)


def render(card: int, size: Size = None) -> str:
    """The symbols for one card. Display only."""
    size = STANDARD if size is None else size
    return RANK_SYMBOLS[rank_of(card, size)] + SUIT_SYMBOLS[suit_of(card, size)]


def hand(text: str, size: Size = None) -> tuple[int, ...]:
    """A holding from whitespace-separated symbols: `hand('5H 5S 5C JD')`."""
    return tuple(parse(part, size) for part in text.split())


def show(cards, size: Size = None) -> str:
    """A holding as symbols, for a failure message worth reading."""
    return ' '.join(render(card, size) for card in cards)

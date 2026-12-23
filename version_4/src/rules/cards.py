"""
Cards, and the two different notions of a card's identity (DESIGN.md §3.1).

The single most quietly dangerous thing in the rules is that a card has **two** numeric meanings
and they disagree for exactly three ranks:

  * **pips**  — what the card adds to the running count during the play. Ace is 1, pip cards
    their face, and `J`, `Q`, `K` are all **10**.
  * **order** — where the rank sits for pairs and runs. Thirteen distinct positions, ace **low**,
    and runs do **not** wrap: `Q-K-A` is not a run.

A `King` is worth 10 to the count and is a different rank from a `Queen`, and any implementation
that stores one integer per card gets one of those two facts wrong. So `Rank` exposes them as two
separately named accessors and its `.value` is neither of them — it is the display symbol, which
cannot be mistaken for arithmetic (§7.2).

Suits matter only through flushes and his nobs (§3.3), which is what makes §3.6's suit-rotation
canonicalization exact rather than an approximation.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

#: the largest a single card can contribute to the running count
MAX_PIPS = 10

#: how many cards are dealt to each player before the discard (§3.1)
DEALT = 6

#: how many each keeps after discarding two to the crib
KEPT = 4


class Suit(enum.Enum):
    """
    The four suits. Relevant only to flushes and his nobs.

    Deliberately unordered: nothing in cribbage ranks suits against each other, so giving them an
    order would invent a fact the game does not have.
    """

    CLUBS = 'C'
    DIAMONDS = 'D'
    HEARTS = 'H'
    SPADES = 'S'

    def __repr__(self) -> str:
        return f'Suit.{self.name}'

    def __str__(self) -> str:
        return self.value


class Rank(enum.Enum):
    """
    The thirteen ranks.

    `.value` is the **display symbol** and carries no arithmetic meaning. The two numeric meanings
    are `pips` and `order`, named so that a reader can see which one a piece of code meant.
    """

    ACE = 'A'
    TWO = '2'
    THREE = '3'
    FOUR = '4'
    FIVE = '5'
    SIX = '6'
    SEVEN = '7'
    EIGHT = '8'
    NINE = '9'
    TEN = 'T'
    JACK = 'J'
    QUEEN = 'Q'
    KING = 'K'

    @property
    def order(self) -> int:
        """
        Position for runs and adjacency: 0 for the ace through 12 for the king.

        Ace is low and there is no wrap, so `KING.order + 1` is off the end rather than the ace.
        """
        return _ORDER[self]

    @property
    def pips(self) -> int:
        """What this rank adds to the running count: 1–10, with every face card 10."""
        return min(_ORDER[self] + 1, MAX_PIPS)

    def __repr__(self) -> str:
        return f'Rank.{self.name}'

    def __str__(self) -> str:
        return self.value


#: built once rather than derived from `.value`, so that neither numeric meaning is ever an
#: accident of how the symbols happen to sort
_ORDER = {rank: index for index, rank in enumerate(Rank)}

RANKS = tuple(Rank)
SUITS = tuple(Suit)


@dataclass(frozen=True, slots=True, order=False)
class Card:
    """
    One card. Immutable and hashable, so it can key a dict and sit in a frozenset.

    Not ordered: cards are compared by rank where a comparison is meant, and a bare `<` between
    cards would silently pick one of the two numeric meanings above.
    """

    rank: Rank
    suit: Suit

    @property
    def pips(self) -> int:
        """Convenience for the running count — see `Rank.pips`."""
        return self.rank.pips

    @property
    def order(self) -> int:
        """Convenience for runs and pairs — see `Rank.order`."""
        return self.rank.order

    def __repr__(self) -> str:
        return f'{self.rank.value}{self.suit.value}'

    def __str__(self) -> str:
        return repr(self)


#: the full 52-card deck, in a fixed order so that a seeded shuffle is reproducible (§7.3.4)
DECK: tuple[Card, ...] = tuple(Card(rank, suit) for suit in SUITS for rank in RANKS)

#: card -> its position in `DECK`
_POSITION: dict[Card, int] = {card: index for index, card in enumerate(DECK)}


def position(card: Card) -> int:
    """
    A card's index in `DECK` — the one numbering the array-shaped parts of the project use.

    Worth having in exactly one place. `DECK` is suit-major, so a module that invents its own
    `rank * 4 + suit` layout produces indices that look plausible, stay in range, and silently
    denote different cards to every other module.
    """
    return _POSITION[card]


def rank_of(index):
    """Rank order of a deck position, for the vectorized paths."""
    return index % len(RANKS)


def suit_of(index):
    """Suit index of a deck position, for the vectorized paths."""
    return index // len(RANKS)


def card(text: str) -> Card:
    """
    Parse `'5H'`, `'TS'`, `'AC'` — a rank symbol followed by a suit symbol.

    Exists for tests and for the log format, where hand-worked cases from §3 are far easier to
    read as `'5H 5S 5D JC'` than as constructor calls. Ten is `T`, never `10`, so every card is
    exactly two characters.
    """
    if len(text) != 2:
        raise ValueError(f'a card is two characters, rank then suit: got {text!r}')
    symbol, suit = text[0].upper(), text[1].upper()
    try:
        return Card(Rank(symbol), Suit(suit))
    except ValueError as exc:
        raise ValueError(f'not a card: {text!r}') from exc


def hand(text: str) -> tuple[Card, ...]:
    """Parse a whitespace-separated run of cards: `hand('5H 5S 5D JC')`."""
    return tuple(card(token) for token in text.split())

"""
Reading and writing cards for people (DESIGN.md §3.1).

The readable face of `jit/cards.py`: parsing, rendering and deck construction. No arithmetic about
what a card is happens here, so there is one statement of it and this calls it.

**A rank symbol is not a value.** `T`, `J`, `Q` and `K` are four different ranks that are all worth
ten to the count, and the symbol names the rank. A deck with fewer ranks uses the first of these
symbols, so a five-rank deck runs `A` to `5` and has no jack at all.
"""
from version_6.src.jit.cards import card_of, rank_of, suit_of
from version_6.src.rules.size import Size

RANK_SYMBOLS = 'A23456789TJQK'
SUIT_SYMBOLS = 'CDHS'


def deck_of(size: Size) -> tuple:
    """Every card of a deck this size, in order."""
    return tuple(range(size.deck))


def ranks_in(holding, size: Size) -> tuple:
    """
    The rank multiset of a holding, sorted. **What the play reads of it, and nothing more.**

    Every use of a suit in `jit/play.py` is `rank_of` decoding a card, so two holdings with the
    same rank multiset are worth the same from any position. That is what lets a belief fold to
    its classes, and this is the one place the folding is stated.
    """
    return tuple(sorted(int(rank_of(card, size.suits)) for card in holding))


def of_rank(holding, rank: int, size: Size) -> int:
    """
    A card of `rank` from `holding`. **Any will do: the play reads no suit.**

    The tuple-level counterpart of `jit/play.slot_of_rank`, which answers the same question for a
    kernel's array and returns a slot rather than a card. This one exists because a decision is
    cached as a rank and has to be turned back into a card the seat actually holds.
    """
    for card in holding:
        if rank_of(card, size.suits) == rank:
            return int(card)
    raise ValueError(f'no card of rank {rank} in {holding}')


def is_jack(card: int, size: Size) -> bool:
    """Whether `card` is the rank that scores his nobs. False where the deck has no such rank."""
    return size.jack is not None and int(rank_of(card, size.suits)) == size.jack


def render(card: int, size: Size) -> str:
    """How `card` is written, as a rank symbol and a suit symbol."""
    if not 0 <= card < size.deck:
        raise ValueError(f'{card} is not a card of a {size.deck}-card deck')
    rank = RANK_SYMBOLS[int(rank_of(card, size.suits))]
    return f'{rank}{SUIT_SYMBOLS[int(suit_of(card, size.suits))]}'


def parse(text: str, size: Size) -> int:
    """The card `text` names, as `AS` or `TH`."""
    got = text.strip().upper()
    if len(got) != 2:
        raise ValueError(f'{text!r} does not name one card')
    rank = RANK_SYMBOLS.find(got[0])
    suit = SUIT_SYMBOLS.find(got[1])
    if not 0 <= rank < size.ranks:
        raise ValueError(f'{text!r} names no rank of a {size.ranks}-rank deck')
    if not 0 <= suit < size.suits:
        raise ValueError(f'{text!r} names no suit of a {size.suits}-suit deck')
    return int(card_of(rank, suit, size.suits))


def hand(text: str, size: Size) -> tuple:
    """Several cards, space separated, as in `'5C 5D 5S JH'`."""
    return tuple(parse(one, size) for one in text.split())


def show(cards, size: Size) -> str:
    """Several cards written back out, space separated. The inverse of `hand`."""
    return ' '.join(render(one, size) for one in cards)

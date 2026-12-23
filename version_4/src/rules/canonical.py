"""
Suit-rotation canonicalization (DESIGN.md §3.6), and the round trip back to physical cards.

Suits matter to cribbage only through two rules — a flush needs them all equal, and his nobs needs
one to match the starter — and **both are invariant under relabelling the suits**. So two holdings
that differ only by a permutation of suits score identically against correspondingly permuted
starters, and collapsing them loses nothing.

That makes this reduction **exact rather than an approximation** (§12.4), which is worth being
precise about: it is the reason 20,358,520 six-card hands become 962,988 nodes, and the reason the
discard stage is tractable at all. Nothing about it trades accuracy for size.

§3.7 lists this and *the mapping back to physical cards* together, because a canonical form that
cannot be un-applied is useless for serving: the solver picks a discard in canonical space and the
player has to be told which real cards to throw.
"""
from __future__ import annotations

from itertools import permutations

from version_4.src.rules.cards import SUITS, Card, Suit

#: every relabelling of the four suits — the full symmetric group, because cribbage gives suits
#: no order and no meaning beyond equality
SUIT_MAPS: tuple[dict[Suit, Suit], ...] = tuple(
    dict(zip(SUITS, order)) for order in permutations(SUITS)
)

#: a fixed suit order, used only to break ties when choosing a representative
_SUIT_INDEX = {suit: index for index, suit in enumerate(SUITS)}


def _key(cards: tuple[Card, ...]) -> tuple[tuple[int, int], ...]:
    """Sort key for a holding: rank first, then the arbitrary-but-fixed suit order."""
    return tuple(sorted((c.rank.order, _SUIT_INDEX[c.suit]) for c in cards))


def canonicalize(cards: tuple[Card, ...]) -> tuple[tuple[Card, ...], tuple[int, ...]]:
    """
    The canonical representative of a holding, and where each of its cards came from.

    Returns `(canonical, sources)` where `canonical[i]` is the *i*-th card of the representative
    and `sources[i]` is the index of the physical card in `cards` that became it. That second
    return value is the round trip §3.7 requires: a solver that chooses canonical positions can
    map them straight back to cards the player is holding.

    The representative is the smallest holding, over all 24 suit relabellings, under a rank-major
    ordering. Which relabelling wins does not matter; that the choice is *deterministic* does.
    """
    best_key = None
    best: tuple[tuple[Card, ...], tuple[int, ...]] | None = None
    for mapping in SUIT_MAPS:
        relabelled = [Card(c.rank, mapping[c.suit]) for c in cards]
        order = sorted(
            range(len(cards)),
            key=lambda i: (relabelled[i].rank.order, _SUIT_INDEX[relabelled[i].suit]),
        )
        key = tuple((relabelled[i].rank.order, _SUIT_INDEX[relabelled[i].suit]) for i in order)
        if best_key is None or key < best_key:
            best_key = key
            best = (tuple(relabelled[i] for i in order), tuple(order))
    return best


def canonical_form(cards: tuple[Card, ...]) -> tuple[Card, ...]:
    """Just the representative, when the round trip is not needed."""
    return canonicalize(cards)[0]


def equivalent(left: tuple[Card, ...], right: tuple[Card, ...]) -> bool:
    """True when one holding is a suit relabelling of the other."""
    return canonical_form(left) == canonical_form(right)


def restore(canonical_indices, sources: tuple[int, ...]) -> tuple[int, ...]:
    """
    Map positions chosen in canonical space back to positions in the original holding.

    The other half of §3.7's round trip. `sources` comes from `canonicalize`; pass the canonical
    positions a solver selected and get back the indices of the physical cards to act on.
    """
    return tuple(sources[i] for i in canonical_indices)

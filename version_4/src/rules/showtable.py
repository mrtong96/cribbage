"""
The show score of every four-card holding against every starter (DESIGN.md §3.3, §6.3).

Stage 1 needs the *mean* show value of a keep, for 962,988 nodes times fifteen discards. The
tempting shortcut is to derive that mean in closed form — the rank contribution is a small table,
the flush and his nobs have one-line formulas — and it is fast. It is also a **second description
of the scoring rules**, sitting next to the first one in `scoring.py` and free to drift from it.
§3.7 names the crib's five-card flush rule and his nobs as exactly the rules that fail quietly, and
every bug this project has caught in a search came from a re-derivation disagreeing with the
engine. So this module derives nothing.

It tabulates what the engine actually says — `score_show`, once per `(four cards, starter)` — and
every consumer takes its mean by **subtracting the starters it cannot see**:

    mean over unseen  =  (total over all 52  −  the cards known to be gone)  /  how many remain

That is the same correction the solver already applies to the opponent's discards, pointed at the
starter instead: a holding blocks its own starters, and removing them is exact rather than
approximate (§12.4). It also settles a question v3 had to patch after the fact — a four-card table
averaged over 48 starters cannot know about the two cards its owner threw, and those are gone too,
so the average has to be over 46 (§6.3). Here the caller names every card that is gone, so the
denominator is never implicit.

**Cost.** `C(52,4) x 52` cells, both variants, is about nine minutes and 28 MB — paid once and
cached like any other rules constant (§7.3). Less than the per-node correction v3 used, because
this pays once per *holding* rather than once per node.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

from version_4.src.jit.ranking import binomials, ranks
from version_4.src.rules.cards import DECK, SUITS, Card
from version_4.src.rules.constants import cached
from version_4.src.rules.hand import PER_HEELS
from version_4.src.rules.limits import LAYS
from version_4.src.rules.scoring import score_show

#: four-card holdings in a 52-card deck — the row count of both tables
NUM_HOLDINGS = 270_725

#: jacks in a deck, for the heels term
NUM_JACKS = len(SUITS)

#: starters a player can still see once they hold six — the average stage 1 needs (§6.3)
UNSEEN_FROM_SIX = len(DECK) - 6

#: starters unseen from a four-card crib, which is what the crib matrix averages over
UNSEEN_FROM_FOUR = len(DECK) - LAYS

TABLE = 'show_table'

#: `C(n, k)` for ranking a **four**-card holding — one builder, shared with `nodes.CHOOSE_SIX`
CHOOSE_FOUR = binomials(len(DECK), LAYS)


def holding_index(cards) -> np.ndarray:
    """
    Row of a four-card holding, given its deck positions.

    The combinatorial number system — `Σ C(cᵢ, i+1)` over the sorted positions — so the mapping is
    arithmetic rather than a 270,725-entry dictionary, and vectorizes over the whole node table in
    one call.

    Note this is **colexicographic** rank, which is not the order `itertools.combinations` yields.
    The build below therefore writes each holding to `holding_index(...)` rather than to a running
    counter; a test asserts the ranking is a bijection onto `[0, NUM_HOLDINGS)`.

    Args:
        cards: `(..., 4)` of deck positions, in any order along the last axis.
    """
    return ranks(cards, CHOOSE_FOUR, LAYS)


def deck_index(card: Card) -> int:
    """A card's position in `DECK`, which is what both tables are indexed by."""
    return DECK.index(card)


def _build() -> dict[str, np.ndarray]:
    hand = np.zeros((NUM_HOLDINGS, len(DECK)), dtype=np.int8)
    crib = np.zeros((NUM_HOLDINGS, len(DECK)), dtype=np.int8)
    positions = {card: index for index, card in enumerate(DECK)}

    for held in combinations(DECK, LAYS):
        row = int(holding_index([positions[card] for card in held]))
        for column, starter in enumerate(DECK):
            if starter in held:
                continue                          # a holding cannot be its own starter
            hand[row, column] = score_show(held, starter, is_crib=False).total
            crib[row, column] = score_show(held, starter, is_crib=True).total
    return {'hand': hand, 'crib': crib}


@lru_cache(maxsize=1)
def tables(rebuild: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """
    `(hand, crib)`, each `(270725, 52)` of show scores.

    Cells where the starter is one of the four held cards are zero and unreachable; `mean_show`
    never reads one, because such a card is always among those known to be gone.
    """
    data = cached(TABLE, _build, rebuild=rebuild)
    return data['hand'], data['crib']


def mean_show(holding, gone, is_crib: bool = False) -> np.ndarray:
    """
    Mean show score over every starter not in `gone`.

    Args:
        holding: `(N, 4)` deck positions of the cards being scored.
        gone: `(N, g)` deck positions of every card known to be off the table, which **must include
            the holding itself**. For a discard that means all six dealt cards, not the four kept —
            see the module note.
        is_crib: the crib scores a flush only across all five cards (§3.7).
    """
    rows = tables()[1 if is_crib else 0][holding_index(holding)]
    blocked = np.take_along_axis(rows, np.asarray(gone), axis=1).sum(axis=1)
    return (rows.sum(axis=1) - blocked) / (len(DECK) - np.shape(gone)[1])


def mean_heels(jacks_gone, unseen: int = UNSEEN_FROM_SIX) -> np.ndarray:
    """
    Mean value of the starter turning up a jack — two points to the dealer before a card is played.

    Priced beside the show because it is blocked the same way: a hand holding jacks has made its
    own heels less likely, and stage 1 has to see that (§6.3). Nothing is re-derived here —
    `PER_HEELS` is a constant of the rules, not a formula standing in for one.
    """
    return PER_HEELS * (NUM_JACKS - np.asarray(jacks_gone)) / unseen


if __name__ == '__main__':
    built_hand, built_crib = tables(rebuild=True)
    print(f'{built_hand.shape[0]:,} holdings x {built_hand.shape[1]} starters; '
          f'max hand {built_hand.max()}, max crib {built_crib.max()}')

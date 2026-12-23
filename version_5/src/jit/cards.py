"""
What a card *is*, compiled once (DESIGN.md §3.1, §6.5).

Three one-line rules that both the play and the show need, and that version_4 had twice: a readable
copy in the rules and a packed one in the kernels, converted at an unwritten boundary. §6.5 allows
one implementation of each rule and does not make an exception for small ones -- a rule short enough
to retype is a rule short enough to retype *differently*.

**The two numeric meanings of a card live here** and are separately named, because they disagree for
exactly the court ranks and anything storing one integer per card gets one of the two facts wrong:

  * `value_of` -- what the card adds to the running count. Ace one, pip cards their face, and the
    court ranks all the same;
  * `rank_of` -- where the rank sits for pairs and runs. Ace low, and runs do not wrap.

**Scalars rather than the packed `rules` array**, deliberately. §7.2 measured a runtime scalar
against a baked literal at **+0.1%**, so taking `court` and `suits` as arguments costs nothing and
lets the show call these from Python without building a rules array to do it. The array is for
kernels that already hold one.
"""
from __future__ import annotations

from numba import njit


@njit(cache=True, inline='always')
def value_of(rank, court):
    """What a rank adds to the running count -- **not** its position for pairs and runs."""
    return rank + 1 if rank + 1 < court else court


@njit(cache=True, inline='always')
def rank_of(card, suits):
    """The rank index: what matters for pairs, runs and the show."""
    return card // suits


@njit(cache=True, inline='always')
def suit_of(card, suits):
    """The suit index: relevant only to the flush and his nobs (§3.3)."""
    return card % suits


@njit(cache=True, inline='always')
def card_of(rank, suit, suits):
    """The card with this rank and suit -- the inverse of the two above."""
    return rank * suits + suit

"""
What the opponent is holding, before a card is laid.

This is the **approximate** half of the prototype, and deliberately so: stage 1's discard solution
says which four cards each seat keeps, and that solution is reused rather than re-derived. What gets
solved exactly is the play on top of it.

Two steps:

  * **the marginal.** Every six-card node carries a weight and a throw distribution, and each
    `(node, throw)` names a keep. Summing weight times throw probability over all of them gives
    `P(keep class | seat)` exactly, for the policy actually served;
  * **the blockers.** The opponent cannot hold what the hero is holding. `availability` grades that
    rather than gating it — holding two fives makes a third much less likely, not merely possible —
    and §7.4 records that getting this wrong by *masking* instead of reweighting put a fifth of the
    belief mass in the wrong place, a bug no self-consistency test found.

**One approximation is left standing.** Blocking is applied on ranks, not suits, so a hero holding
three clubs does not reduce the chance the opponent has a club flush as much as it truly should. The
flush bit is inert for the outcome at 120-120 — nobody ever shows — and enters only through the
trained key, so the error is second order here. It would not be, at a state where hands reach a show.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from version_4.src.discard.nodes import nodes
from version_4.src.discard.serving import throw_distribution
from version_4.src.pegging.exploit import availability
from version_4.src.rules.limits import all_keeps
from version_4.src.rules.seats import Seat

#: four of each rank in a deck, which is what `availability` grades against
COPIES = 4

SLOT = {Seat.PONE: 0, Seat.DEALER: 1}


@lru_cache(maxsize=1)
def keep_ranks() -> tuple[tuple[int, ...], ...]:
    """The 1,820 keep classes as sorted rank tuples, in the index order stage 1 uses."""
    return tuple(tuple(sorted(getattr(card, 'order', card) for card in keep))
                 for keep in all_keeps())


@lru_cache(maxsize=1)
def marginal() -> np.ndarray:
    """
    `(2, keeps, 2)` — `P(keep class, flush | seat)` under the served discard policy.

    Summed over the node table rather than sampled, so it is exact for the policy it describes. The
    last axis is the flush bit, which only the 715 classes of four distinct ranks can carry.
    """
    table = nodes()
    cumulative = throw_distribution(0.0)
    weight = table.weight.astype(np.float64)
    out = np.zeros((2, len(keep_ranks()), 2))

    for seat in range(2):
        # a cumulative row differenced back into per-throw probability
        chances = np.diff(cumulative[seat], axis=1, prepend=0.0)
        for throw in range(chances.shape[1]):
            share = weight * chances[:, throw]
            np.add.at(out[seat], (table.keep_index[:, throw].astype(np.intp),
                                  table.keep_flush[:, throw].astype(np.intp)), share)
    return out / out.sum(axis=(1, 2), keepdims=True)


def belief(seen: tuple[int, ...], seat: Seat, floor: float = 1e-12):
    """
    What the opponent on `seat` may be holding, given the ranks the hero can see.

    Args:
        seen: every rank the hero holds — all six dealt cards, not the four kept. A card thrown to
            the crib is still one the opponent cannot have.

    Returns `[(ranks, flush, probability)]`, normalised, with impossible holdings dropped rather
    than left at zero so the solver never walks them.
    """
    prior = marginal()[SLOT[seat]]
    out = []
    for index, ranks in enumerate(keep_ranks()):
        room = availability(seen, ranks, COPIES)
        if room <= 0.0:
            continue
        for flush in (0, 1):
            weight = prior[index, flush] * room
            if weight > floor:
                out.append((ranks, flush, weight))
    total = sum(weight for _, _, weight in out)
    return [(ranks, flush, weight / total) for ranks, flush, weight in out]

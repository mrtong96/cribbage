"""
The show: scoring four cards plus the starter (DESIGN.md §3.3).

Three of the six rules here are the ones §3.7 flags as most likely to be got wrong quietly, and
each is called out where it is implemented:

  * the **crib's flush** needs all five cards, where a hand's needs only four;
  * **runs** are order-insensitive and counted with multiplicity, so a duplicated rank multiplies
    the run rather than adding a second one;
  * **his nobs** is a Jack among the four held cards matching the starter's suit — the starter
    being a Jack is *his heels* and belongs to the cut (§3.1), not to the show.

The maximum is 29, and `test_scoring.py` pins that hand by name.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from version_4.src.rules.cards import Card, Rank

#: the count a subset has to reach to score
FIFTEEN = 15

#: the shortest sequence that counts as a run
MIN_RUN = 3

#: points awarded per scoring event
PER_FIFTEEN = 2
PER_PAIR = 2
PER_NOBS = 1

#: a four-card flush in hand; the crib cannot score this (see `_flush`)
HAND_FLUSH = 4

#: a five-card flush, the only kind the crib can score
FULL_FLUSH = 5


@dataclass(frozen=True, slots=True)
class ShowScore:
    """
    A show broken down by source.

    The breakdown is not decoration: §13 has to tell a learner *why* a hand scored what it did,
    and recomputing that separately from the total is how the two drift apart.
    """

    fifteens: int = 0
    pairs: int = 0
    runs: int = 0
    flush: int = 0
    nobs: int = 0

    @property
    def total(self) -> int:
        return self.fifteens + self.pairs + self.runs + self.flush + self.nobs

    def __repr__(self) -> str:
        parts = [
            f'{name}={value}'
            for name, value in (
                ('fifteens', self.fifteens), ('pairs', self.pairs), ('runs', self.runs),
                ('flush', self.flush), ('nobs', self.nobs),
            )
            if value
        ]
        return f'ShowScore({", ".join(parts) or "0"} -> {self.total})'


def _fifteens(five: tuple[Card, ...]) -> int:
    """Every distinct subset whose **pips** sum to fifteen, two points each."""
    total = 0
    for size in range(2, len(five) + 1):
        for subset in combinations(five, size):
            if sum(item.pips for item in subset) == FIFTEEN:
                total += PER_FIFTEEN
    return total


def _pairs(five: tuple[Card, ...]) -> int:
    """
    Every distinct pair of equal **rank**, two points each.

    A triple is three pairs (6) and a quad is six pairs (12), which falls out of counting pairs
    rather than being special-cased.
    """
    counts = Counter(item.rank for item in five)
    return sum(n * (n - 1) // 2 for n in counts.values()) * PER_PAIR


def _runs(five: tuple[Card, ...]) -> int:
    """
    Every maximal run of three or more consecutive ranks, one point per card, with multiplicity.

    Order-insensitive by construction — the cards are bucketed by rank and the buckets walked in
    rank order, so how they were dealt or played never enters. A duplicated rank **multiplies**
    the run (a double run of three is 8: two runs of three, plus the pair scored by `_pairs`)
    rather than producing a second independent run, which is why the product of the multiplicities
    is the right combination and a sum would not be.

    Aces are low and there is no wrap, because `Rank.order` is a position rather than a modulus.
    """
    counts = Counter(item.rank.order for item in five)
    total = 0
    for start in sorted(counts):
        if start - 1 in counts:
            continue                                   # not the bottom of its run
        length, multiplier, position = 0, 1, start
        while position in counts:
            length += 1
            multiplier *= counts[position]
            position += 1
        if length >= MIN_RUN:
            total += length * multiplier
    return total


def _flush(held: tuple[Card, ...], starter: Card, is_crib: bool) -> int:
    """
    Four in hand scores four, five scores five — **and the crib scores only five**.

    This asymmetry is the one §3.7 puts first, because a crib flush of four is worth nothing at
    all and an implementation that shares one code path between hand and crib will happily award
    it.
    """
    suits = {item.suit for item in held}
    if len(suits) != 1:
        return 0
    if starter.suit in suits:
        return FULL_FLUSH
    return 0 if is_crib else HAND_FLUSH


def _nobs(held: tuple[Card, ...], starter: Card) -> int:
    """
    A Jack among the **held** cards whose suit matches the starter.

    The starter itself being a Jack is his heels, which the dealer pegs at the cut (§3.1) and
    which never appears here.
    """
    return PER_NOBS if any(
        item.rank is Rank.JACK and item.suit is starter.suit for item in held
    ) else 0


def score_show(held: tuple[Card, ...], starter: Card, is_crib: bool = False) -> ShowScore:
    """
    Score four held cards against the starter.

    Args:
        held: the four cards kept, or the four in the crib.
        starter: the cut card. Joins the five for every rule except `nobs` and the flush.
        is_crib: crib flushes need all five cards (§3.3).
    """
    if len(held) != 4:
        raise ValueError(f'a show is four cards plus the starter; got {len(held)}')
    five = (*held, starter)
    return ShowScore(
        fifteens=_fifteens(five),
        pairs=_pairs(five),
        runs=_runs(five),
        flush=_flush(held, starter, is_crib),
        nobs=_nobs(held, starter),
    )

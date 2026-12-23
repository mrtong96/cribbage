"""
The sound outer bound on the histogram boundary (DESIGN.md §8.2).

§8.2 defines the **histogram boundary** as the states where `K(S)` puts non-negligible mass on
outcomes in which *both* players reach 121 — there the totals-only histogram cannot say who
crossed first, and §7.1.2's abstraction fails. Measuring that needs a kernel, which needs a
policy, which needs `W`, which needs the boundary. §8.2 breaks the circle with a bound needing
none of them:

> if `s + max_hand < 121` for either player, at most one **can** cross, so the state is certainly
> outside.

Everything therefore rests on how tight `max_hand` is, and the honest answer is that a bound
derived by argument is nearly useless: reasoning per lay gives one player `4 x (12 + 2 + 1) = 60`
pegging points, a dealer ceiling of 120, and a bound that settles almost nothing. So `max_hand`
comes from the exhaustive search in `rules/limits.py` instead.

**Sound in one direction only**, which is the direction that matters. A `True` from
`certainly_outside` is a guarantee; a `False` means *unknown*, not *inside*. Over-reporting
unknown states costs time at M8 and never costs accuracy.
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Iterator

import numpy as np

from version_4.src.lattice.state import LatticeState, all_states
from version_4.src.rules.cards import DEALT, DECK, KEPT, RANKS, SUITS
from version_4.src.rules.hand import TARGET
from version_4.src.rules.limits import keep_limit
from version_4.src.rules.seats import Seat
from version_4.src.rules.showlimits import all_keys, crib_limit, show_limit

#: copies of each rank in a deck — what constrains one player's holding given the other's
COPIES = len(SUITS)


@dataclass(frozen=True, slots=True)
class Ceiling:
    """The most each seat can take from one hand, and where each term comes from."""

    pone: int
    dealer: int

    def of(self, seat: Seat) -> int:
        return self.dealer if seat is Seat.DEALER else self.pone

    def __repr__(self) -> str:
        return f'Ceiling(pone={self.pone}, dealer={self.dealer})'


def ceiling() -> Ceiling:
    """
    The most one player can score in a single hand, per seat.

    The dealer carries three terms the pone does not — the crib, his heels, and a higher pegging
    ceiling, because laying second closes patterns rather than opening them (§3.2). Keeping the
    seats apart matters: a single figure for both would use the dealer's everywhere and widen the
    unknown region for no reason.

    **The maximum of the sum, not the sum of the maxima.** The keep that pegs best is not the keep
    that shows best, so adding the two independent maxima describes a holding nobody can be dealt.
    Taking the largest `peg(k) + show(k)` over a single `k` gives 48 for the pone and 77 for the
    dealer, against 53 and 82 for the independent sums — five points of ceiling on each seat,
    which is the same error as adding two 29-point shows to get a 60-point dealer, one level up.

    The pone's worst case is `4 4 5 5` (pegs 24, shows 24); the dealer's is `3 3 4 4` (pegs 29,
    shows 48).
    """
    return Ceiling(
        pone=_seat_ceiling(Seat.PONE),
        dealer=_seat_ceiling(Seat.DEALER),
    )


@lru_cache(maxsize=None)
def _seat_ceiling(seat: Seat) -> int:
    """The largest `peg + show` attained by any single keep."""
    return max(own_ceiling(keep, suited, seat) for keep, suited in all_keys())


@lru_cache(maxsize=None)
def own_ceiling(keep: tuple[int, ...], suited: bool, seat: Seat) -> int:
    """
    The most a player holding exactly this keep can score, in this seat.

    Conditioned on the cards rather than on the seat alone: four kings cannot approach what
    `5 5 5 J` can, and §8.2's bound is much tighter when it knows which it is looking at.
    """
    return keep_limit(keep, seat) + show_limit(keep, suited, seat)


@lru_cache(maxsize=None)
def opponent_ceiling(keep: tuple[int, ...], seat: Seat) -> int:
    """
    The most the **opponent** can score, given the cards I hold and the seat they sit in.

    The other half of §8.2's condition, which asks whether *both* players can cross — so bounding
    only the holder leaves the question half answered. My cards constrain theirs: if I hold all
    four fives, no hand of theirs contains one.

    Maximised over every keep still available to them and over both suit possibilities, since I
    know their rank options but not their suits. An upper bound rather than an average: their
    holding is further constrained by the six-card deal and the crib, and none of that is assumed
    here.
    """
    mine = Counter(keep)
    best = 0
    for other, other_suited in all_keys():
        if any(count + mine[rank] > COPIES for rank, count in Counter(other).items()):
            continue
        best = max(best, own_ceiling(other, other_suited, seat))
    return best


def certainly_outside(
    state: LatticeState,
    limits: Ceiling | None = None,
    keep: tuple[int, ...] | None = None,
    suited: bool = False,
) -> bool:
    """
    True when this state is **certainly** outside the histogram boundary.

    Each player is checked against the ceiling for the seat they actually hold, which is already
    tighter than checking both against the larger of the two.

    Pass `keep` to condition on the hero's actual cards. Both sides then tighten: the hero against
    what their own holding can produce, and the villain against what is *left in the deck* once
    the hero's cards are accounted for. Without a keep the worst case over all holdings is used,
    which is the right answer when the question is about a state rather than a deal.
    """
    if keep is not None:
        return (state.hero + own_ceiling(tuple(sorted(keep)), suited, state.seat) < TARGET
                or state.villain + opponent_ceiling(tuple(sorted(keep)), state.seat.other) < TARGET)
    limits = ceiling() if limits is None else limits
    return (state.hero + limits.of(state.seat) < TARGET
            or state.villain + limits.of(state.seat.other) < TARGET)


def outside_states(limits: Ceiling | None = None) -> Iterator[LatticeState]:
    limits = ceiling() if limits is None else limits
    for state in all_states():
        if certainly_outside(state, limits):
            yield state


@dataclass(frozen=True, slots=True)
class BoundReport:
    """What the sound bound actually buys, as a number rather than an impression."""

    ceiling: Ceiling
    total: int
    outside: int

    @property
    def unknown(self) -> int:
        return self.total - self.outside

    @property
    def fraction_outside(self) -> float:
        return self.outside / self.total if self.total else 0.0

    def __repr__(self) -> str:
        return (f'BoundReport({self.ceiling}, outside={self.outside:,}/{self.total:,} = '
                f'{self.fraction_outside:.1%}, unknown={self.unknown:,})')


def report(limits: Ceiling | None = None) -> BoundReport:
    """
    Count the states the sound bound settles. This is M2's deliverable.

    The number says how much of §8.2's circularity the bound actually breaks, and therefore how
    much weight M8's kernel-derived boundary has to carry. It is a real result either way: a large
    unknown region means the sound bound is a formality rather than a shortcut.
    """
    limits = ceiling() if limits is None else limits
    return BoundReport(
        ceiling=limits,
        total=sum(1 for _ in all_states()),
        outside=sum(1 for _ in outside_states(limits)),
    )


# --- what the ceilings look like over real deals -------------------------------------------------

@dataclass(frozen=True, slots=True)
class Spread:
    """A distribution summarised the way §8.2 quotes it."""

    label: str
    minimum: int
    p1: float
    p5: float
    median: float
    mean: float
    p95: float
    p99: float
    maximum: int
    deviation: float

    def row(self) -> str:
        return (f'| {self.label} | {self.minimum} | {self.p1:.0f} | {self.p5:.0f} | '
                f'{self.median:.0f} | {self.mean:.1f} | {self.p95:.0f} | {self.p99:.0f} | '
                f'{self.maximum} | {self.deviation:.1f} |')


def _spread(label: str, values) -> Spread:
    array = np.asarray(values, dtype=float)
    percentile = lambda p: float(np.percentile(array, p))
    return Spread(label, int(array.min()), percentile(1), percentile(5), percentile(50),
                  float(array.mean()), percentile(95), percentile(99), int(array.max()),
                  float(array.std()))


def deal_ceilings(samples: int = 4000, seed: int = 0) -> dict[str, Spread]:
    """
    The ceiling distribution over **deals**, not over keeps.

    A player is dealt six cards and *chooses* which two to throw, so conditioning on a four-card
    keep skips the decision that matters. Each sampled deal is scored three ways per seat:

      * **own** — the best ceiling reachable over the fifteen discards;
      * **opponent, worst discard** and **opponent, best discard** — the range the thrower can put
        the other player in.

    Those two coincide for the dealer and differ for the pone, which is not a quirk of the
    measurement but the rule: the pone's throw lands in the *dealer's* crib, so only the pone has
    anything to defend with. It is the only place in a hand where a discard reaches across the
    table.
    """
    rng = random.Random(seed)
    keys = all_keys()
    index = {key: position for position, key in enumerate(keys)}
    counts = np.zeros((len(keys), len(RANKS)), dtype=np.int8)
    for position, (ranks, _) in enumerate(keys):
        for rank in ranks:
            counts[position, rank] += 1

    own_table = {seat: np.array([own_ceiling(k, s, seat) for k, s in keys]) for seat in Seat}
    # the opponent's own-cards term, with the crib held out so a discard can be priced into it
    bare = {seat: np.array([keep_limit(k, seat) + show_limit(k, s, Seat.PONE) for k, s in keys])
            for seat in Seat}
    # pegging on its own — the phase the boundary is really about, since only the play can be
    # interrupted mid-hand (§3.4)
    peg_table = {seat: np.array([keep_limit(k, seat) for k, _ in keys]) for seat in Seat}

    gathered = {seat: {'own': [], 'opp_max': [], 'opp_min': [], 'peg': [], 'opp_peg': []}
                for seat in Seat}
    for _ in range(samples):
        six = rng.sample(DECK, DEALT)
        mine = np.zeros(len(RANKS), dtype=np.int8)
        for held in six:
            mine[held.rank.order] += 1
        available = np.all(counts <= (COPIES - mine), axis=1)
        throws = list(combinations(range(DEALT), DEALT - KEPT))

        slots = []
        for thrown in throws:
            kept = [six[i] for i in range(DEALT) if i not in thrown]
            slots.append(index[(tuple(sorted(c.rank.order for c in kept)),
                                len({c.suit for c in kept}) == 1)])

        for seat in Seat:
            gathered[seat]['own'].append(max(int(own_table[seat][i]) for i in slots))
            gathered[seat]['peg'].append(max(int(peg_table[seat][i]) for i in slots))
            gathered[seat]['opp_peg'].append(int(peg_table[seat.other][available].max()))

            theirs = int(bare[seat.other][available].max())
            if seat is Seat.PONE:
                cribs = [crib_limit((six[a].rank.order, six[b].rank.order)) for a, b in throws]
                gathered[seat]['opp_max'].append(theirs + max(cribs))
                gathered[seat]['opp_min'].append(theirs + min(cribs))
            else:
                gathered[seat]['opp_max'].append(theirs)
                gathered[seat]['opp_min'].append(theirs)

    out = {}
    for seat in Seat:
        for name, label in (('own', 'my best'), ('opp_max', "theirs, my worst throw"),
                            ('opp_min', "theirs, my best throw"),
                            ('peg', 'my best, pegging only'),
                            ('opp_peg', 'theirs, pegging only')):
            out[f'{seat.name.lower()}/{name}'] = _spread(
                f'{seat.name.lower()} — {label}', gathered[seat][name])
    return out

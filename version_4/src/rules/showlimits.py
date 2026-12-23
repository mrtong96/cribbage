"""
The most a player can score *without pegging*, per keep and per seat (DESIGN.md §8.2).

The other half of §8.2's ceiling, `limits.py` being the pegging half. The pone's term is their
show alone; the dealer's is `show + crib + heels`, maximised **jointly** — which matters, because
adding two 29-point maxima gives 60 and the true figure is **53**. A 29 hand needs all four fives,
so a 29 crib cannot sit beside it. The best configuration found is a 29 hand (`5 5 5 J`, cut a
five) next to a 24 crib (`4 4 6 6`), and seven points of ceiling ride on taking the joint maximum
rather than the sum of the parts.

**Suits are the whole difficulty**, and they enter twice.

*Within a configuration*, the bonuses trade against each other and cannot simply be added:

  * a **keep flush** needs four distinct ranks, all one suit — scoring 4, or 5 if the starter
    shares that suit, which additionally needs the starter's rank absent from the keep;
  * a **crib flush** scores only as five cards (§3.3), so it pins the starter's suit;
  * **his nobs** needs a jack in the keep matching the starter's suit, which a keep flush in a
    *different* suit rules out entirely.

So the maximum is found by splitting on **suit scenario**, each imposing explicit rank
constraints, and maximising the rank-only score subject to them. Every flush forces distinct
ranks, which costs pairs — the trade this module resolves rather than assumes.

*Across keeps*, whether a flush is possible **at all** is part of the key. Four distinct ranks in
mixed suits can never score one, so `(ranks, suited)` is the unit rather than ranks alone, and
crediting every distinct-rank keep with a flush would overstate a third of the table by four
points. Only distinct ranks can be suited — two cards of one rank must differ in suit — so the
space is 1,820 unsuited plus `C(13,4) = 715` suited = **2,535 keys**, not 3,640.

The rank-only score comes from the real `score_show`, with suits assigned so no flush can occur
and the flush and nobs components discarded. Reusing the tested scorer rather than writing a
second one on bare ranks is deliberate: a second scoring path is a second thing to get wrong
(§7.4).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np

from version_4.src.rules.cards import RANKS, SUITS, Card, Rank
from version_4.src.rules.constants import cached
from version_4.src.rules.hand import PER_HEELS
from version_4.src.rules.limits import LAYS, all_keeps
from version_4.src.rules.scoring import FULL_FLUSH, HAND_FLUSH, PER_NOBS, score_show
from version_4.src.rules.seats import Seat

_COPIES = len(SUITS)
_JACK = Rank.JACK.order


def _cards(multiset: tuple[int, ...]) -> tuple[Card, ...]:
    """
    Four cards with the given ranks and **four different suits**, so no flush is possible.

    Position-based suit assignment also gives repeated ranks distinct suits, which is what makes
    a multiset like `5,5,5,5` a legal holding rather than the same card four times.
    """
    return tuple(Card(RANKS[rank], SUITS[index]) for index, rank in enumerate(multiset))


def rank_score(multiset: tuple[int, ...], starter: int, is_crib: bool = False) -> int:
    """
    Fifteens, pairs and runs only — the part of a show that suits cannot influence.

    Computed by the real scorer and then stripped of its flush and nobs components, so this
    inherits every scoring rule rather than restating any of them.
    """
    held = _cards(multiset)
    cut = Card(RANKS[starter], SUITS[_COPIES - 1])
    score = score_show(held, cut, is_crib=is_crib)
    return score.fifteens + score.pairs + score.runs


@dataclass(frozen=True, slots=True)
class Best:
    """The best joint total found, and the configuration that reaches it."""

    total: int
    keep: tuple[int, ...]
    crib: tuple[int, ...]
    starter: int
    bonus: int
    scenario: str

    def __repr__(self) -> str:
        return (f'Best({self.total} = ranks {self.total - self.bonus} + suits {self.bonus}, '
                f'{self.scenario}, keep={self.keep}, crib={self.crib}, starter={self.starter})')


def _suit_bonus(keep, crib, starter, keep_distinct, crib_distinct) -> tuple[int, str]:
    """
    The best suit bonus this configuration can actually realise, and which scenario gives it.

    Each branch states the rank conditions that make its suit assignment possible; the branches
    are ordered so that the first feasible one is also the largest.
    """
    jack_in_keep = _JACK in keep
    starter_off_keep = starter not in keep
    starter_off_crib = starter not in crib
    disjoint = not (set(keep) & set(crib))

    # everything one suit: nine distinct ranks, both flushes, and nobs if a jack is held
    if (keep_distinct and crib_distinct and disjoint
            and starter_off_keep and starter_off_crib):
        return (FULL_FLUSH * 2 + (PER_NOBS if jack_in_keep else 0), 'both flushes, one suit')
    # keep flush in one suit, crib flush with the starter in another: no nobs, suits differ
    if keep_distinct and crib_distinct and starter_off_crib:
        return (HAND_FLUSH + FULL_FLUSH, 'keep flush 4 + crib flush 5')
    if crib_distinct and starter_off_crib:
        # A crib flush pins the starter's suit to the crib's, so nobs needs the jack of *that*
        # suit in the keep — which is only free if the crib is not already holding it.
        nobs = jack_in_keep and starter != _JACK and _JACK not in crib
        return (FULL_FLUSH + (PER_NOBS if nobs else 0), 'crib flush')
    if keep_distinct and starter_off_keep:
        return (FULL_FLUSH + (PER_NOBS if jack_in_keep else 0), 'keep flush 5')
    if keep_distinct:
        return (HAND_FLUSH, 'keep flush 4')
    if jack_in_keep and starter != _JACK:
        return (PER_NOBS, 'nobs')
    return (0, 'no suit bonus')


def all_keys() -> list[tuple[tuple[int, ...], bool]]:
    """
    Every keep a ceiling can be conditioned on: `(rank multiset, suited)`.

    A rank multiset alone is not enough. Four distinct ranks in mixed suits can **never** score a
    flush, so crediting every distinct-rank keep with one overstates its ceiling — and a flush is
    worth four or five points, which is not a rounding error on a bound.

    Suited is only possible when the four ranks are distinct, because two cards of one rank must
    differ in suit. So the space is 1,820 unsuited plus `C(13,4) = 715` suited = **2,535** keys,
    not 3,640.
    """
    keys: list[tuple[tuple[int, ...], bool]] = []
    for keep in all_keeps():
        keys.append((keep, False))
        if len(set(keep)) == LAYS:
            keys.append((keep, True))
    return keys


def _keep_suit_bonus(keep, starter, suited: bool) -> int:
    """
    The best suit bonus a keep alone can realise — no crib, so nothing competes for the starter.

    Suited keeps score the flush; unsuited ones cannot, however distinct their ranks. Both can
    take nobs, but by different routes: a suited keep's jack already wears the flush suit, so it
    needs the starter to share it, while an unsuited keep is free to place its jack in whichever
    suit the starter turns out to be.
    """
    jack = _JACK in keep
    if suited:
        # the starter can join the flush only if its rank is not already in the keep — the card
        # would otherwise be one the keep is holding
        if starter not in keep:
            return FULL_FLUSH + (PER_NOBS if jack else 0)
        return HAND_FLUSH
    return PER_NOBS if jack and starter != _JACK else 0


def compute_show_limits() -> dict[str, np.ndarray]:
    """
    The most each seat can score **without pegging**, for every keep.

    Per keep rather than globally, because §8.2's ceiling is a claim about a *player holding
    particular cards*: someone keeping four kings cannot reach the ceiling someone keeping
    `5 5 5 J` can, and using the global figure everywhere throws that away. Keys on the same 1,820
    keeps the kernel does (§7.1.1), so the two tables line up.

    The pone's term is their show alone; the dealer's is `show + crib + heels`, maximised jointly
    over cribs and starters. 1,820 keeps x 1,820 cribs x 13 starters is ~43M configurations, but
    the rank scores are **separable given the starter** — only 1,820 x 13 distinct keep scores and
    as many crib scores — so the inner loop is two lookups, a card-count check and a
    suit-feasibility test.
    """
    keeps = all_keeps()
    keys = all_keys()
    counts = np.zeros((len(keeps), len(RANKS)), dtype=np.int8)
    for index, keep in enumerate(keeps):
        for rank in keep:
            counts[index, rank] += 1
    index_of = {keep: index for index, keep in enumerate(keeps)}
    distinct = np.array([len(set(k)) == LAYS for k in keeps])

    keep_scores = np.array([[rank_score(k, s) for s in range(len(RANKS))] for k in keeps])
    crib_scores = np.array([[rank_score(k, s, is_crib=True) for s in range(len(RANKS))]
                            for k in keeps])

    pone = np.zeros(len(keys), dtype=np.int16)
    dealer = np.zeros(len(keys), dtype=np.int16)
    identity = np.eye(len(RANKS), dtype=np.int8)

    for row, (keep, suited) in enumerate(keys):
        i = index_of[keep]
        best_pone = best_dealer = 0
        for starter in range(len(RANKS)):
            if counts[i, starter] >= _COPIES:
                continue
            heels = PER_HEELS if starter == _JACK else 0
            own = int(keep_scores[i, starter])
            best_pone = max(best_pone, own + _keep_suit_bonus(keep, starter, suited))

            room = _COPIES - counts[i] - identity[starter]
            for j in np.nonzero(np.all(counts <= room, axis=1))[0]:
                bonus, _ = _suit_bonus(
                    keep, keeps[j], starter, suited, bool(distinct[j]))
                total = own + heels + int(crib_scores[j, starter]) + bonus
                if total > best_dealer:
                    best_dealer = total
        pone[row], dealer[row] = best_pone, best_dealer

    return {
        'keeps': np.array([k for k, _ in keys], dtype=np.int8),
        'suited': np.array([s for _, s in keys], dtype=bool),
        'pone': pone,
        'dealer': dealer,
    }


def show_limits(rebuild: bool = False) -> dict[str, np.ndarray]:
    """The cached per-keep table."""
    return cached('show_limits', compute_show_limits, rebuild=rebuild)


def show_limit(keep: tuple[int, ...], suited: bool, seat: Seat) -> int:
    """
    The non-pegging ceiling for one keep and seat.

    `suited` is part of the key, not a hint: an unsuited keep can never score a flush however
    distinct its ranks, and asking for a suited row of a keep with a repeated rank is a bug rather
    than a rounding — two cards of one rank cannot share a suit.
    """
    table = show_limits()
    wanted = np.array(sorted(keep), dtype=np.int8)
    rows = (np.all(table['keeps'] == wanted, axis=1) & (table['suited'] == suited)).nonzero()[0]
    if not len(rows):
        raise KeyError(f'{keep} suited={suited} is not a legal keep')
    return int(table['dealer' if seat is Seat.DEALER else 'pone'][rows[0]])


def show_max(seat: Seat) -> int:
    """The worst case over keeps — what §8.2's bound uses when the holding is unknown."""
    table = show_limits()
    return int(table['dealer' if seat is Seat.DEALER else 'pone'].max())


if __name__ == '__main__':
    table = show_limits(rebuild=True)
    print(f"{len(table['keeps'])} keys, {int(table['suited'].sum())} suited")
    for seat in Seat:
        print(f'  {seat.name:6s} max over keeps = {show_max(seat)}')


# --- the crib, on its own ----------------------------------------------------------------------
#
# `show_limits['dealer']` bundles show, crib and heels, which is what a ceiling wants. Asking what
# a *discard* costs needs the crib term by itself: the two cards a player throws are two of the
# crib's four, and for the pone they are a gift to the opponent. `show_limits['pone']` is already
# the show term alone — the show does not depend on which seat holds it — so only the crib is
# missing.

def compute_crib_limits() -> dict[str, np.ndarray]:
    """
    The most a crib can be worth, given two of its four cards.

    Keyed by the thrown pair as a rank multiset — `C(14,2) = 91` of them — and maximised over the
    other two cards, the starter and every legal suit assignment. This is what makes "which
    discard hurts least" answerable: the pone's throw is two cards of the dealer's crib, and the
    difference between the best and worst pair is the defensive lever a discard policy has.

    Heels rides along, since it is decided by the same starter.
    """
    pairs = [p for p in combinations_with_replacement(range(len(RANKS)), 2)
             if all(p.count(r) <= _COPIES for r in set(p))]
    best = np.zeros(len(pairs), dtype=np.int16)

    for index, thrown in enumerate(pairs):
        thrown_counts = Counter(thrown)
        top = 0
        for other in pairs:
            counts = thrown_counts + Counter(other)
            if any(count > _COPIES for count in counts.values()):
                continue
            crib = tuple(sorted((*thrown, *other)))
            distinct = len(set(crib)) == LAYS
            for starter in range(len(RANKS)):
                if counts[starter] >= _COPIES:
                    continue
                flush = FULL_FLUSH if (distinct and starter not in crib) else 0
                heels = PER_HEELS if starter == _JACK else 0
                top = max(top, rank_score(crib, starter, is_crib=True) + flush + heels)
        best[index] = top

    return {'pairs': np.array(pairs, dtype=np.int8), 'best': best}


def crib_limits(rebuild: bool = False) -> dict[str, np.ndarray]:
    return cached('crib_limits', compute_crib_limits, rebuild=rebuild)


def crib_limit(thrown: tuple[int, int]) -> int:
    """The crib ceiling given the two cards thrown into it."""
    table = crib_limits()
    wanted = np.array(sorted(thrown), dtype=np.int8)
    rows = np.all(table['pairs'] == wanted, axis=1).nonzero()[0]
    if not len(rows):
        raise KeyError(f'{thrown} is not a legal discard')
    return int(table['best'][rows[0]])

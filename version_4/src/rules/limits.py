"""
The most a player can peg, per keep and per seat, computed exhaustively (DESIGN.md §8.2, §7.3).

§8.2's sound boundary bound is `s + max_hand < 121`, so its usefulness is entirely decided by how
tight `max_hand` is. Argument gives a very loose one: per lay, a player can take at most a quad
(12), a count (2) and a closing point (1), so four lays cap them at 60 — which puts a dealer's
ceiling at 120 and leaves the bound settling almost nothing. The exhaustive figures are less than
half that.

**The two seats differ, and it is not a small difference.** The pone leads (§3.2), so the dealer
lays *second* — and laying second is what lets a player close a pattern rather than open it. On
the same eight cards, both hands `A A 2 2`, the dealer takes 2 + 12 + 2 + 12 + 1 = **29** while
the pone can reach only **24**. Searching one seat and calling the answer "the maximum"
understates the dealer by five, and the dealer is the seat §8.2's bound turns on.

**The table is per keep**, because a ceiling is a claim about a player holding *particular cards*,
and the spread is enormous. As pone, four kings peg at most **5** — all worth ten, so they cannot
make fifteen, cannot run, and mostly cannot be laid at all, leaving little beyond a go — while
`A A 2 2` reaches **20**. Collapsing that to one worst-case figure throws away almost everything
the holding tells you. Keyed on the same 1,820 rank multisets the kernel uses (§7.1.1), so the
tables line up. `max_peg()` is then derived from it: the largest per-keep limit *is* the global
one, since every deal gives a seat some keep.

The search is checked against **brute force through the real `pegging.py`** rather than against a
second search of its own kind (`tests/rules/test_limits.py`). That has already caught three bugs
here: a search seeded only on lead, a terminal that never awarded the last card, and an opponent
whose cards were assigned so lazily they could always find a card that fit — which deleted the
*go*, and with it the reset that the pone's four kings depend on to score at all.

**Why this is affordable.** Pegging depends only on ranks — suits enter cribbage solely through
the flush and his nobs (§3.6), neither of which the play can see — and exactly eight cards are
laid. One memoized search over `(remaining ranks, series tail, count, cards left each side, turn)`
covers a keep in ~60 ms, so the whole table is about four minutes, once. It is cached with the
rules build that produced it, as §7.3.2 requires of every artifact.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np

from version_4.src.rules.cards import MAX_PIPS, RANKS
from version_4.src.rules.constants import cached
from version_4.src.rules.pegging import (
    FIFTEEN, MAX_COUNT, MIN_RUN, PER_FIFTEEN, PER_GO, PER_PAIR, PER_THIRTY_ONE,
)
from version_4.src.rules.seats import Seat

#: cards one player lays during the play
LAYS = 4

_PIPS = tuple(min(index + 1, MAX_PIPS) for index in range(len(RANKS)))
_COPIES = 4


def _lay_points(tail: tuple[int, ...], count: int) -> int:
    """Points for the card just appended — the same rules as `pegging.py`, on bare ranks."""
    points = PER_FIFTEEN if count == FIFTEEN else (PER_THIRTY_ONE if count == MAX_COUNT else 0)
    same = 1
    for rank in reversed(tail[:-1]):
        if rank != tail[-1]:
            break
        same += 1
    if same >= 2:
        return points + (same * (same - 1) // 2) * PER_PAIR
    for size in range(len(tail), MIN_RUN - 1, -1):
        window = tail[-size:]
        if len(set(window)) == size and max(window) - min(window) == size - 1:
            return points + size
    return points


def all_keeps() -> list[tuple[int, ...]]:
    """
    Every 4-card holding a player can keep, as a sorted rank multiset.

    `C(16,4) = 1,820` of them, which is §3.6's keep count — the same object the kernel is keyed
    by (§7.1.1), so a limit computed per keep drops straight into the places that need it.
    """
    return [combo for combo in combinations_with_replacement(range(len(RANKS)), LAYS)
            if all(combo.count(rank) <= _COPIES for rank in set(combo))]


def keep_key(keep: tuple[int, ...]) -> str:
    """A JSON-safe name for a keep: rank orders, ascending, comma separated."""
    return ','.join(str(rank) for rank in sorted(keep))


def compute_keep_limit(keep: tuple[int, ...], seat: Seat) -> int:
    """
    The most this keep can peg from this seat, over every opponent holding and every play.

    Tighter than the global maximum by construction, and tighter in a way that matters: §8.2's
    bound is `s + max_hand < 121`, and a player holding four kings cannot approach the ceiling a
    player holding `A A 2 2` can. The global figure is the worst case over all keeps; this is the
    worst case given what is actually held.

    The opponent's four cards are chosen freely from whatever the deck still allows, so this
    remains an upper bound over deals rather than an average over them.
    """
    mine_start = tuple(sorted(keep))
    pool_start = tuple(_COPIES - mine_start.count(rank) for rank in range(len(RANKS)))

    def their_options(pool, count, floor):
        """Ranks the opponent could hold and lay here, given everything already committed."""
        room = MAX_COUNT - count
        return [r for r in range(len(RANKS)) if pool[r] and floor <= _PIPS[r] <= room]

    def can_decline(pool, count, theirs, floor):
        """
        Whether the opponent can consistently hold `theirs` cards and be unable to lay any.

        The opponent's hand is chosen as the search goes, so it must not be allowed to produce a
        fitting card out of nowhere: saying *go* is only available if enough cards exist that are
        both too big for the room and no smaller than what earlier declines already committed to.
        """
        room = MAX_COUNT - count
        return sum(pool[r] for r in range(len(RANKS)) if _PIPS[r] > room and _PIPS[r] >= floor) \
            >= theirs

    @lru_cache(maxsize=None)
    def search(mine, pool, tail, count, theirs, floor, my_turn, last_was_mine):
        """
        `floor` is a lower bound on the pips of every card the opponent still holds.

        It exists because a lazily-assigned opponent would otherwise be able to play whenever any
        card in the deck fits, which silently deletes the *go* — and with it the reset and the
        fresh count that follow. That understates the ceiling: the pone holding four kings scores
        5, not 3, precisely by taking a go at 30 and then making fifteen and thirty-one in the
        next series. Committing to "all their cards are bigger than this" is what makes declining
        to play a consistent choice rather than an assumption.
        """
        if not mine and theirs == 0:
            # the last card, unless the lay reached 31, which pays two instead (§3.2)
            return (PER_GO if count != MAX_COUNT else 0) if last_was_mine else 0

        if my_turn:
            playable = [r for r in set(mine) if count + _PIPS[r] <= MAX_COUNT]
        else:
            playable = their_options(pool, count, floor) if theirs else []

        best = None
        for rank in playable:
            after, total = (*tail, rank), count + _PIPS[rank]
            if my_turn:
                rest = list(mine)
                rest.remove(rank)
                value = _lay_points(after, total) + search(
                    tuple(rest), pool, after, total, theirs, floor, False, True)
            else:
                rest = list(pool)
                rest[rank] -= 1
                value = search(mine, tuple(rest), after, total, theirs - 1, floor, True, False)
            best = value if best is None else max(best, value)

        # nobody on turn can lay, or the opponent chooses to be unable to
        stuck = not playable
        if not my_turn and theirs and can_decline(pool, count, theirs, floor):
            stuck = True
        if stuck:
            raised = max(floor, MAX_COUNT - count + 1) if not my_turn and theirs else floor
            mine_can = any(count + _PIPS[r] <= MAX_COUNT for r in set(mine))
            theirs_can = bool(theirs) and bool(their_options(pool, count, raised))
            if my_turn and theirs_can:
                value = search(mine, pool, tail, count, theirs, raised, False, last_was_mine)
            elif not my_turn and mine_can:
                value = search(mine, pool, tail, count, theirs, raised, True, last_was_mine)
            else:
                taken = (0 if count == MAX_COUNT else PER_GO) if last_was_mine else 0
                value = taken + search(mine, pool, (), 0, theirs, raised,
                                       not last_was_mine, last_was_mine)
            best = value if best is None else max(best, value)

        return 0 if best is None else best

    return search(mine_start, pool_start, (), 0, LAYS, 1, seat is Seat.PONE, False)


def compute_keep_limits() -> dict[str, np.ndarray]:
    """
    The pegging ceiling for every `(seat, keep)` — 1,820 keeps x 2 seats, about four minutes.

    Every deal gives a seat some keep, so the largest per-keep limit is also the global maximum —
    `max_peg()` reads it off rather than searching separately.
    """
    keeps = all_keeps()
    table = {
        'keeps': np.array(keeps, dtype=np.int8),
        'pone': np.array([compute_keep_limit(k, Seat.PONE) for k in keeps], dtype=np.int8),
        'dealer': np.array([compute_keep_limit(k, Seat.DEALER) for k in keeps], dtype=np.int8),
    }
    return table


def keep_limits(rebuild: bool = False) -> dict[str, np.ndarray]:
    """The cached per-keep table, built on first use and checked against the rules build."""
    return cached('peg_limits', compute_keep_limits, rebuild=rebuild)


def keep_limit(keep: tuple[int, ...], seat: Seat) -> int:
    """One row of the table, by keep and seat."""
    table = keep_limits()
    wanted = np.array(sorted(keep), dtype=np.int8)
    matches = np.all(table['keeps'] == wanted, axis=1).nonzero()[0]
    if not len(matches):
        raise KeyError(f'{keep} is not a legal keep')
    return int(table['dealer' if seat is Seat.DEALER else 'pone'][matches[0]])


@lru_cache(maxsize=1)
def max_peg() -> dict[Seat, int]:
    """
    The global maximum per seat, taken from the per-keep table.

    Every deal gives a seat *some* keep, so the largest per-keep limit is the global one. Derived
    rather than searched separately, which means `compute_max_peg`'s independent search is free to
    act as a cross-check instead of as the source (`tests/rules/test_limits.py`).
    """
    table = keep_limits()
    return {Seat.PONE: int(table['pone'].max()), Seat.DEALER: int(table['dealer'].max())}


def regenerate(rebuild: bool = True) -> dict[Seat, int]:
    """Build the per-keep table and report the maxima it implies."""
    keep_limits(rebuild=rebuild)
    max_peg.cache_clear()
    return max_peg()


if __name__ == '__main__':
    print(regenerate())

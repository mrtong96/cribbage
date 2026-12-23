"""
What the rest of the hand is worth, once the opening window is over (DESIGN.md §18.5 V2).

§18.5 solves plies 1-4 exactly against a frozen continuation. This is the continuation: for every
position `window.py` says the window can end in, and every pair of holdings a deal can put behind
it, the pegging differential to the **pone** when both seats play the served table to the end.

**Everything here is an expectation over the belief priors, not a minimax.** Neither side is shown
the other's cards. The value is computed for a *pair* of holdings, but `policy` is only ever asked
about the acting seat's own information set, so what comes out is what a real strategy scores rather
than what a clairvoyant one could. A tail valued by revealing both hands would bound a different
game and a head solved against it would inherit the optimism silently.

**This module is the obvious description, and it is meant to stay that way.** `tail_table.py` is the
fast one and the two are checked against each other, in the same relationship `mini_pegging/exact.py`
has with the trained machinery. The scorers are not re-derived either: pairs and runs come from
`rules/pegging.py`, memoised on the rank sequence. Only the go, the reset and last card are written
out here, because those are control flow rather than scoring — and §7.4 permits that transcription
exactly as far as something checks it.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from version_4.src.pegging import window
from version_4.src.pegging.key import HELD
from version_4.src.rules.cards import RANKS, SUITS, Card
from version_4.src.rules.pegging import (FIFTEEN, MAX_COUNT, PER_FIFTEEN, PER_GO, PER_PAIR,
                                         PER_THIRTY_ONE, _pair_points, _run_points)

PIPS = window.PIPS

#: one representative card of each rank per copy, so the borrowed scorers can be handed real cards
_CARDS = [[Card(rank, suit) for suit in SUITS] for rank in RANKS]


@lru_cache(maxsize=None)
def lay_points(series: tuple[int, ...], rank: int) -> int:
    """
    What laying `rank` onto `series` scores, asked of the rules rather than restated.

    The suits are arbitrary and only exist because the scorers take cards: distinct copies are used
    for repeated ranks so a pair is never mistaken for the same card twice.
    """
    seen: dict[int, int] = {}
    cards = []
    for value in (*series, rank):
        cards.append(_CARDS[value][seen.get(value, 0)])
        seen[value] = seen.get(value, 0) + 1

    total = sum(card.pips for card in cards)
    points = _pair_points(tuple(cards)) + _run_points(tuple(cards))
    if total == FIFTEEN:
        points += PER_FIFTEEN
    if total == MAX_COUNT:
        points += PER_THIRTY_ONE
    return points


@lru_cache(maxsize=None)
def drop(hand: tuple[int, ...], rank: int) -> tuple[int, ...]:
    """`hand` without one copy of `rank`."""
    rest = list(hand)
    rest.remove(rank)
    return tuple(rest)


def expected(mine: tuple[int, ...], theirs: tuple[int, ...], policy,
             series: tuple[int, ...] = (), count: int = 0, turn: int = 0, last: int = -1,
             said_go: int = 0, flush: tuple[int, int] = (0, 0), cache: dict = None) -> float:
    """
    The pegging differential to the **pone** from here, when both seats play `policy`.

    The two holdings must be ones a deck can supply -- at most four of a rank across both seats.
    `window.reachable` is what enforces that, and a build only ever walks cells it admits; handed an
    impossible pair this raises rather than returning a plausible number for a hand that cannot be
    dealt.

    Args:
        mine, theirs: the pone's and dealer's remaining ranks.
        policy: `(seat, hand, series, count, opp_left, flush, said_go) -> (ranks, probabilities)`,
            asked only about the acting seat's own information set.
        cache: memo across calls, supplied by the caller so a sweep over pairs shares its subgames.
            The flush bits are part of the key: two calls differing only in them are different
            values, and a memo that left them out would serve one for the other.
    """
    cache = {} if cache is None else cache
    key = (mine, theirs, series, count, turn, last, said_go, flush)
    got = cache.get(key)
    if got is not None:
        return got

    hands = (mine, theirs)
    if not hands[0] and not hands[1]:
        value = 0.0 if last < 0 else (PER_GO if last == 0 else -PER_GO)
        cache[key] = value
        return value

    options = window.playable(hands[turn], count)
    if not options:
        if window.playable(hands[1 - turn], count):
            # this seat says go; the other plays on, and now knows it
            value = expected(mine, theirs, policy, series, count, 1 - turn, last, 1, flush, cache)
        else:
            award = 0.0 if last < 0 else (PER_GO if last == 0 else -PER_GO)
            opener = 1 - last if hands[1 - last] else last
            value = award + expected(mine, theirs, policy, (), 0, opener, -1, 0, flush, cache)
        cache[key] = value
        return value

    ranks, spread = policy(turn, hands[turn], series, count, len(hands[1 - turn]),
                           flush[turn], said_go)
    value = 0.0
    for rank, chance in zip(ranks, spread):
        if chance <= 0.0:
            continue
        scored = lay_points(series, rank)
        after = ((drop(mine, rank), theirs) if turn == 0 else (mine, drop(theirs, rank)))
        total = count + PIPS[rank]
        signed = scored if turn == 0 else -scored
        if total == MAX_COUNT:
            opener = 1 - turn if after[1 - turn] else turn
            rest = (0.0 if not after[0] and not after[1]
                    else expected(after[0], after[1], policy, (), 0, opener, -1, 0, flush, cache))
        else:
            rest = expected(after[0], after[1], policy, series + (rank,), total, 1 - turn, turn,
                            said_go, flush, cache)
        value += chance * (signed + rest)
    cache[key] = value
    return value


def spread(mine: tuple[int, ...], theirs: tuple[int, ...], policy,
           series: tuple[int, ...] = (), count: int = 0, turn: int = 0, last: int = -1,
           said_go: int = 0, flush: tuple[int, int] = (0, 0), cache: dict = None) -> dict:
    """
    `{(pone points, dealer points): probability}` from here -- `expected`, uncollapsed.

    A differential answers how far ahead the pone came out, which is everything an EV objective
    wants and not enough for `W`: crossing 121 depends on both absolute scores and on which of them
    crossed first. This is the same recursion with the award kept as a pair.

    **The distribution is nearly a point mass.** Both holdings are known inside a tail subgame and a
    frozen greedy policy branches only where the table ties, so a cell carries 1.04 outcomes on
    average, 2 at the ninety-ninth percentile and 4 at worst. That is what lets §18.6 store the pair
    rather than the distribution -- and it is also why the approximation is named: the leaf a `W`
    solve wants is `E[W(a, b)]`, and the pair gives it `W(E[a], E[b])`.
    """
    cache = {} if cache is None else cache
    key = (mine, theirs, series, count, turn, last, said_go, flush)
    got = cache.get(key)
    if got is not None:
        return got

    hands = (mine, theirs)
    if not hands[0] and not hands[1]:
        out = ({(0, 0): 1.0} if last < 0 else
               {(PER_GO, 0) if last == 0 else (0, PER_GO): 1.0})
        cache[key] = out
        return out

    options = window.playable(hands[turn], count)
    if not options:
        if window.playable(hands[1 - turn], count):
            out = spread(mine, theirs, policy, series, count, 1 - turn, last, 1, flush, cache)
        else:
            award = (0, 0) if last < 0 else ((PER_GO, 0) if last == 0 else (0, PER_GO))
            opener = 1 - last if hands[1 - last] else last
            out = _shift(spread(mine, theirs, policy, (), 0, opener, -1, 0, flush, cache), award)
        cache[key] = out
        return out

    ranks, weights = policy(turn, hands[turn], series, count, len(hands[1 - turn]),
                            flush[turn], said_go)
    out: dict = {}
    for rank, chance in zip(ranks, weights):
        if chance <= 0.0:
            continue
        scored = lay_points(series, rank)
        gained = (scored, 0) if turn == 0 else (0, scored)
        after = ((drop(mine, rank), theirs) if turn == 0 else (mine, drop(theirs, rank)))
        total = count + PIPS[rank]
        if total == MAX_COUNT:
            opener = 1 - turn if after[1 - turn] else turn
            rest = ({(0, 0): 1.0} if not after[0] and not after[1]
                    else spread(after[0], after[1], policy, (), 0, opener, -1, 0, flush, cache))
        else:
            rest = spread(after[0], after[1], policy, series + (rank,), total, 1 - turn, turn,
                          said_go, flush, cache)
        for cell, share in _shift(rest, gained).items():
            out[cell] = out.get(cell, 0.0) + chance * share
    cache[key] = out
    return out


def _shift(rows: dict, by: tuple[int, int]) -> dict:
    """Add an award to every outcome in a distribution."""
    if by == (0, 0):
        return rows
    out: dict = {}
    for (pone, dealer), share in rows.items():
        cell = (pone + by[0], dealer + by[1])
        out[cell] = out.get(cell, 0.0) + share
    return out


def pair(rows: dict) -> tuple[float, float]:
    """`(E[pone points], E[dealer points])` from a spread."""
    return (sum(pone * share for (pone, _d), share in rows.items()),
            sum(dealer * share for (_p, dealer), share in rows.items()))


#: how far `crossing` tracks the pone. Four covers the corner exactly -- a seat needing five or more
#: from the tail is one the tail rarely carries over at all -- and four nibbles fit a `uint16`.
REACH = 4

#: the pone never got there on this line
NEVER = 15


def schedule(mine: tuple[int, ...], theirs: tuple[int, ...], policy,
             series: tuple[int, ...] = (), count: int = 0, turn: int = 0, last: int = -1,
             said_go: int = 0, flush: tuple[int, int] = (0, 0)) -> list:
    """
    `[(seat, points), ...]` — the tail's awards **in the order the rules make them**.

    `spread` collapses a line to the pair it leaves, and a pair cannot say which point landed first.
    Near the target that is the whole question: at `(120, 120)` both seats need one point and 71.9%
    of the leaf mass has both of them getting one, so the pair decides three-quarters of the board
    by a convention rather than by the rules (§18.6 W8).

    **The modal line, not a distribution over lines.** A tail cell carries 1.04 outcomes on average
    because both holdings are known inside it and the frozen policy branches only on ties, so the
    highest-weighted action at each turn *is* the line for all but a few percent of cells. That is
    the same approximation the pair already makes, in the same place, and for the same reason.
    """
    awards: list = []
    hands = [tuple(mine), tuple(theirs)]
    while True:
        if not hands[0] and not hands[1]:
            if last >= 0:
                awards.append((last, PER_GO))
            return awards

        if not window.playable(hands[turn], count):
            if window.playable(hands[1 - turn], count):
                turn, said_go = 1 - turn, 1          # this seat says go; the other plays on
                continue
            if last >= 0:
                awards.append((last, PER_GO))
            if not hands[0] and not hands[1]:
                return awards
            turn = 1 - last if (last >= 0 and hands[1 - last]) else max(last, turn)
            series, count, last, said_go = (), 0, -1, 0
            continue

        ranks, weights = policy(turn, hands[turn], series, count, len(hands[1 - turn]),
                                flush[turn], said_go)
        # the likeliest action, and the **lowest rank** among ties -- which is the rule
        # `tail_table._line` follows, and a tie is common enough that the two disagreeing would
        # compare different lines rather than the same line computed twice
        best = max(weights)
        rank = min(rank for rank, weight in zip(ranks, weights) if weight >= best - 1e-12)
        scored = lay_points(series, rank)
        if scored:
            awards.append((turn, scored))
        hands[turn] = drop(hands[turn], rank)
        total = count + PIPS[rank]
        if total == MAX_COUNT:
            if not hands[0] and not hands[1]:
                return awards
            turn = 1 - turn if hands[1 - turn] else turn
            series, count, last, said_go = (), 0, -1, 0
        else:
            series, count, last, turn = series + (rank,), total, turn, 1 - turn


def crossing(awards: list, reach: int = REACH) -> tuple:
    """
    `f(1), ..., f(reach)` — what the **dealer** had when the pone first reached that many points.

    This is the whole ordering question in `reach` small numbers. The pone crossed first exactly
    when `f(needed by the pone) < needed by the dealer`, and when the pone never got there `NEVER`
    says so and the pair decides the rest.
    """
    out = [NEVER] * reach
    pone = dealer = 0
    for seat, points in awards:
        if seat == 0:
            was = pone
            pone += points
            for got in range(was + 1, min(pone, reach) + 1):
                out[got - 1] = min(dealer, NEVER - 1)
        else:
            dealer += points
    return tuple(out)


def crossed(first: tuple, pone_points: float, dealer_points: float,
            wants_pone: int, wants_dealer: int) -> int:
    """
    `1` if the pone won during the play, `-1` if the dealer did, `0` if the hand goes to the shows.

    The order settles it when the pone is within `REACH`; otherwise the pair does, which is the
    residue this table exists to shrink rather than remove.
    """
    took_pone = wants_pone <= round(pone_points)
    took_dealer = wants_dealer <= round(dealer_points)
    if not took_pone and not took_dealer:
        return 0
    if took_pone and not took_dealer:
        return 1
    if took_dealer and not took_pone:
        return -1
    if 1 <= wants_pone <= len(first):
        at = first[wants_pone - 1]
        if at != NEVER:
            return 1 if at < wants_dealer else -1
    return 1                                  # out of the table's reach; the old convention stands


#: the companion table `W` needs: `E[pone + dealer]` per cell, against `VALUES`' `E[pone - dealer]`.
#: Held as a second array rather than folded into one of pairs so `VALUES` stays byte-identical and
#: every EV caller is untouched (§18.6 W3).
TOTALS = 'version_4/resources/models/tail_after_four_totals.npy'

#: the third companion: `f(1..REACH)` a cell, four bits each. What the differential and the
#: total between them cannot say is *which* point landed first, and near the target that is the
#: whole board -- at (120, 120) the pair decides three-quarters of it by convention (§18.6 W8).
ORDER = 'version_4/resources/models/tail_after_four_order.npy'

#: Stored as `uint8` at eighth-point resolution: 490 MB against 1.96 GB at `float32`, for a worst
#: cell error of 0.042 measured over the built table. That is far inside what the consumer can see —
#: a leaf rounds the pair to index an integer `W` grid, so it would take 0.5 to change an answer.
#: The range is 1 to 29 points a hand, and `29 * 8 = 232` fits a byte with room to spare.
TOTAL_SCALE = 8


def compact(totals):
    """The built `float32` totals as the `uint8` the artifact holds."""
    scaled = np.rint(np.asarray(totals, dtype=np.float64) * TOTAL_SCALE)
    if scaled.min() < 0 or scaled.max() > np.iinfo(np.uint8).max:
        raise ValueError(f'totals span {scaled.min()} to {scaled.max()} at scale {TOTAL_SCALE}, '
                         f'which no longer fits a byte')
    return scaled.astype(np.uint8)


def expand(stored):
    """And back, as points."""
    return np.asarray(stored, dtype=np.float32) / TOTAL_SCALE


def split(differential, total):
    """
    `(pone, dealer)` from the two tables. Arithmetic, not an estimate, which is the point of pairing.

    `differential` is `E[a] - E[b]` and `total` is `E[a] + E[b]`. Pass `total` in points — `expand`
    it first if it came off disk. The differential this recovers is the array that was already
    there, which is what makes the check on the second table free.
    """
    differential = np.asarray(differential, dtype=np.float64)
    total = np.asarray(total, dtype=np.float64)
    return (total + differential) / 2.0, (total - differential) / 2.0


def totals(path: str = TOTALS):
    """The companion table, memory-mapped and still packed. `expand` a block to read it."""
    return np.load(path, mmap_mode='r')


def order(path: str = ORDER):
    """The ordering table, memory-mapped. `unpack` a block to read it."""
    return np.load(path, mmap_mode='r')


def unpack(stored, reach: int = REACH) -> np.ndarray:
    """`(..., reach)` — `f(1..reach)` from the packed nibbles."""
    got = np.asarray(stored).astype(np.int64)
    return np.stack([(got >> (4 * slot)) & 0xF for slot in range(reach)], axis=-1)


def served(table, greedy: bool = True):
    """
    The trained table as a policy over rank tuples, which is what a tail walk can ask.

    `serving.TrainedPegging` answers the same question from a `PlayState`; this answers it from the
    ranks a solver carries, and has to agree with it. Two details are easy to get wrong and both are
    copied rather than reinvented:

    * **the action index is the position among the *distinct ranks held*, ascending** -- not among
      the legal ones. A hand that cannot play its lowest card still indexes past it;
    * **a single legal rank is not a decision.** `kernel.play_hand` never keys one, so the table
      would not have the row to find, and asking for it would read a miss as an opinion.

    Memoised on the truncated series, because `key.pack` keeps only the last `PILE_TAIL` cards: two
    histories with the same tail are the same information set as far as the table is concerned.
    """
    from version_4.src.pegging import kernel
    from version_4.src.pegging.key import PILE_TAIL

    @lru_cache(maxsize=1 << 21)
    def weights(seat, hand, tail, count, opp_left, flush, said_go):
        legal = window.playable(hand, count)
        if not legal:
            return (), np.zeros(0)
        if len(legal) == 1:
            return legal, np.ones(1)

        packed = kernel.pack(np.int64(seat), np.int64(count),
                             np.array(hand, dtype=np.int64), np.int64(len(hand)),
                             np.array(tail, dtype=np.int64), np.int64(len(tail)),
                             np.int64(opp_left), np.int64(said_go), np.int64(flush))
        slot = int(kernel.probe(table.keys, packed, False))
        held = sorted(set(hand))
        values = np.zeros(len(legal))
        if slot >= 0:
            learned = table.action_values(slot)
            values = np.array([learned[held.index(rank)] for rank in legal])
        if not greedy:
            return legal, values
        best = values == values.max()                    # ties split evenly, as `serving.Greedy`
        return legal, best / best.sum()

    def policy(seat, hand, series, count, opp_left, flush, said_go):
        return weights(seat, tuple(hand), tuple(series[-PILE_TAIL:]), count, opp_left,
                       flush, said_go)

    return policy


class Layout:
    """
    Where every value of the table lives.

    Ragged on purpose. Of 1.17 billion `(position, holding, holding)` cells only about 42% can be
    dealt at all -- the rest are positions no deck can supply -- and computing them would be most of
    the build. Storing only the reachable ones costs an offset per row and saves 2.7 GB.
    """

    __slots__ = ('values', 'masks', 'offsets', 'total')

    def __init__(self, values, masks, offsets):
        self.values = values
        self.masks = masks
        self.offsets = offsets
        self.total = int(offsets[-1])

    def __len__(self) -> int:
        return len(self.values)

    def mask(self, index: int) -> np.ndarray:
        """The reachability mask of row `index`, unpacked."""
        rows, cols = self.values[index].shape()
        return np.unpackbits(self.masks[index], count=rows * cols).astype(bool).reshape(rows, cols)

    def block(self, table: np.ndarray, index: int) -> np.ndarray:
        """Row `index` of `table` as a dense block, with unreachable cells at zero."""
        value = self.values[index]
        dense = np.zeros(value.shape(), dtype=np.float32)
        dense[self.mask(index)] = table[self.offsets[index]:self.offsets[index + 1]]
        return dense


def plan(depth: int = 4, verbose: bool = False) -> Layout:
    """
    One row per distinct `window.Value`, with what is reachable inside it.

    A position can be arrived at by several routes and a cell is reachable if *any* of them reaches
    it, so the masks are unioned. Rows with nothing reachable are dropped: at depth four exactly one
    such position exists, and it is genuinely unreachable rather than merely rare -- getting there
    needs a double go closing the series after three cards, and a seat holding an ace can never be
    stuck, since that would take a count above thirty and thirty-one is not reachable with three.
    """
    grouped: dict = {}
    for route in window.walk(depth):
        grouped.setdefault(route.value.key(), []).append(route)

    values, masks, offsets = [], [], [0]
    for key, group in grouped.items():
        value = group[0].value
        mask = np.zeros(value.shape(), dtype=bool)
        for route in group:
            mask |= window.reachable(route.laid, route.blocked, value.left)
        window.reachable.cache_clear()
        live = int(mask.sum())
        if not live:
            continue
        values.append(value)
        masks.append(np.packbits(mask.ravel()))
        offsets.append(offsets[-1] + live)
    layout = Layout(values, masks, np.array(offsets, dtype=np.int64))
    if verbose:
        print(f'{len(layout):,} positions, {layout.total:,} reachable cells '
              f'({layout.total * 4 / 1e9:.2f} GB)', flush=True)
    return layout


def walk_row(layout: Layout, index: int, policy, cache: dict = None) -> np.ndarray:
    """
    One row of the table, computed the obvious way. The reference `tail_table.py` is checked against.

    Slow by construction: a row is thousands of pairs and each is a fresh recursion sharing only the
    memo handed in.
    """
    value = layout.values[index]
    mask = layout.mask(index)
    mine_all = window.holdings(value.left[0])
    their_all = window.holdings(value.left[1])
    cache = {} if cache is None else cache
    out = np.empty(int(mask.sum()), dtype=np.float64)
    for slot, (i, j) in enumerate(zip(*np.nonzero(mask))):
        mine, theirs = mine_all[i], their_all[j]
        out[slot] = expected(mine[0], theirs[0], policy, series=value.series, count=value.count,
                             turn=value.turn, last=value.last, said_go=value.said_go,
                             flush=(mine[1], theirs[1]), cache=cache)
    return out


VALUES = 'version_4/resources/models/tail_after_four.npy'
LAYOUT = 'version_4/resources/models/tail_after_four_layout.npz'


def load(values: str = VALUES, layout: str = LAYOUT) -> tuple[np.ndarray, Layout]:
    """
    The built table and the layout that addresses it.

    The values are memory-mapped: at 1.96 GB a caller that only reads some rows should not pay for
    all of them, and a caller that reads all of them pays the same either way.
    """
    got = np.load(layout, allow_pickle=True)
    rows = [window.Value(*key) for key in got['keys']]
    return np.load(values, mmap_mode='r'), Layout(rows, list(got['masks']), got['offsets'])

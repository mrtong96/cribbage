"""
Can the rest of the hand be searched exhaustively? (question 1)

A head that solves plies 1..k needs a value for what follows. v3 froze that to the trained table and
paid for it at the seam (§6.9.3). Solving it instead is only an option if it is affordable, and
"affordable" means two different things:

  * **once, tabulated** — every reachable `(my cards, their cards)` pair solved ahead of time and
    stored, so the head reads a table;
  * **per decision, at play time** — one holding known, the other a belief, resolved live.

Both are measured here. The first is the harder bound and the one that decides whether a 2-ply head
is viable at all, since it leaves six plies to search.

**Everything is valued over the belief priors.** An earlier draft carried a clairvoyant minimax —
both hands visible, both sides optimal — as an "upper bound". It has been deleted rather than kept
for reference. No strategy can see the opponent's cards, so that number bounds nothing a model could
reach, and a head solved against it would inherit the optimism silently. `expected` below is the
honest shape: each side reads only its own information set, and the value of a pair is an
expectation over what the policy actually does.

**The rules are not re-described.** Pairs and runs come from `version_4.src.rules.pegging`, memoised
on the rank sequence; the go, the reset and last card are transcribed once and differential-tested
against the engine in `test_tail.py`. §7.4's rule is that a second description of the rules is only
allowed if something checks it against the first — and it earned that here, catching a missing
last-card award that no aggregate would have shown.
"""
from __future__ import annotations

from functools import lru_cache

from version_4.src.rules.cards import RANKS, SUITS, Card
from version_4.src.rules.pegging import FIFTEEN, MAX_COUNT, _pair_points, _run_points

PIPS = tuple(rank.pips for rank in RANKS)
_CARDS = [[Card(rank, suit) for suit in SUITS] for rank in RANKS]

#: a go is worth one, and reaching thirty-one exactly is worth two *instead* of the go (§3.7)
PER_GO = 1


@lru_cache(maxsize=None)
def lay_points(series: tuple[int, ...], rank: int) -> int:
    """What laying `rank` onto the current series scores, asked of the rules."""
    seen: dict[int, int] = {}
    cards = []
    for value in series + (rank,):
        cards.append(_CARDS[value][seen.get(value, 0)])
        seen[value] = seen.get(value, 0) + 1
    total = sum(card.pips for card in cards)
    points = _pair_points(tuple(cards)) + _run_points(tuple(cards))
    if total == FIFTEEN:
        points += 2
    if total == MAX_COUNT:
        points += 2
    return points


@lru_cache(maxsize=None)
def playable(hand: tuple[int, ...], count: int) -> tuple[int, ...]:
    """Distinct ranks that still fit under thirty-one."""
    return tuple(sorted({rank for rank in hand if count + PIPS[rank] <= MAX_COUNT}))


def drop(hand: tuple[int, ...], rank: int) -> tuple[int, ...]:
    out = list(hand)
    out.remove(rank)
    return tuple(out)


def replay(mine: tuple[int, ...], theirs: tuple[int, ...], choose):
    """
    Play the pegging out under a given chooser, returning `(pone points, dealer points)`.

    Exists to be **differential-tested**. `known` transcribes the go, the thirty-one reset and last
    card rather than borrowing them, and §7.4 only allows a second description of the rules if
    something checks it against the first. This shares that transcription and can be driven by a
    recorded hand, so `version_4`'s engine and this module can be made to play the same cards and
    asked whether they award the same points.

    Args:
        choose: `(seat, own hand, series, count, history) -> rank`, asked only where there is a
            choice. `series` is the current run of cards and resets at thirty-one; `history` is
            every card laid this hand and never resets, which is what a scripted caller needs to
            index a recording and what a richer policy would condition on (§2.5).
    """
    hands = [tuple(sorted(mine)), tuple(sorted(theirs))]
    points = [0, 0]
    series: tuple[int, ...] = ()
    history: tuple[int, ...] = ()
    count = 0
    turn = 0
    last = -1

    while hands[0] or hands[1]:
        options = playable(hands[turn], count)
        if not options:
            if playable(hands[1 - turn], count):
                turn = 1 - turn                     # they say go; the other plays on
                continue
            if last >= 0:
                points[last] += PER_GO              # neither can go on: the go is paid
            series, count = (), 0
            turn = 1 - last if hands[1 - last] else last
            last = -1
            continue
        rank = (options[0] if len(options) == 1
                else choose(turn, hands[turn], series, count, history))
        points[turn] += lay_points(series, rank)
        hands[turn] = drop(hands[turn], rank)
        count += PIPS[rank]
        series += (rank,)
        history += (rank,)
        last = turn
        if count == MAX_COUNT:
            series, count = (), 0
            turn = 1 - last if hands[1 - last] else last
            last = -1
            continue
        turn = 1 - turn
    if last >= 0:
        points[last] += PER_GO                      # last card
    return tuple(points)


def reachable_pairs(size):
    """Every `(mine, theirs)` of `size` cards each that a deck can actually deal."""
    from collections import Counter
    from itertools import combinations_with_replacement

    hands = list(combinations_with_replacement(range(len(RANKS)), size))
    out = []
    for mine in hands:
        left = Counter(mine)
        for theirs in hands:
            if all(left[rank] + count <= 4 for rank, count in Counter(theirs).items()):
                out.append((mine, theirs))
    return hands, out


def expected(mine: tuple[int, ...], theirs: tuple[int, ...], policy,
             series: tuple[int, ...] = (), history: tuple[int, ...] = (), count: int = 0,
             turn: int = 0, last: int = -1, said_go: int = 0,
             flush: tuple[int, int] = (0, 0), cache: dict = None, sensitive=None) -> float:
    """
    The pegging differential to the **pone**, when both sides play `policy`.

    Pair-indexed but *not* clairvoyant, and the difference is the whole point: the value is computed
    for a given pair of holdings, but neither player is allowed to see the other's. `policy` reads
    only the acting seat's own information set, so this is an expectation over what a real strategy
    does — the leaf value a head solver can legitimately be built on.

    Args:
        policy: `(seat, hand, series, count, opp_left, flush, said_go) -> (ranks, probabilities)`.
        cache: memo across calls, keyed on everything the value depends on. Supplied by the caller
            so a sweep over pairs shares its subgames, which is most of what makes this affordable.
        sensitive: optional `(seat, hand, series, count, opp_left, said_go) -> bool`, asked whether
            the flush bit changes what `policy` does at this key. See `touched`.
    """
    return touched(mine, theirs, policy, series, history, count, turn, last, said_go, flush,
                   cache, sensitive)[0]


def touched(mine: tuple[int, ...], theirs: tuple[int, ...], policy,
            series: tuple[int, ...] = (), history: tuple[int, ...] = (), count: int = 0,
            turn: int = 0, last: int = -1, said_go: int = 0,
            flush: tuple[int, int] = (0, 0), cache: dict = None,
            sensitive=None) -> tuple[float, int]:
    """
    `(value, mark)` — the same walk as `expected`, plus which seats' flush bits could have mattered.

    `mark` is a two-bit set: bit `s` is on if seat `s` acted anywhere in this subtree at a key where
    `sensitive` says the flush bit changes the policy. **If bit `s` is off, flipping seat `s`'s flush
    bit cannot change the value** — the policy is identical at every node that seat reaches, so the
    reachable set is identical too, so the whole subtree is. That is exact, not a heuristic, and it
    is what lets the variant-F table skip most of its extra cells rather than compute them.

    One control flow, not two: `expected` is this function with the mark dropped. §7.4's rule is that
    a second description of the rules needs checking against the first, and the cheapest way to obey
    it is not to write one.
    """
    cache = {} if cache is None else cache
    # the flush bits belong in the key: they change what `policy` returns, so two calls that differ
    # only in them are different values. Leaving them out silently served one for the other.
    key = (mine, theirs, series, count, turn, last, said_go, flush)
    got = cache.get(key)
    if got is not None:
        return got

    hands = (mine, theirs)
    if not hands[0] and not hands[1]:
        got = (0.0 if last < 0 else (PER_GO if last == 0 else -PER_GO), 0)
        cache[key] = got
        return got

    options = playable(hands[turn], count)
    if not options:
        if playable(hands[1 - turn], count):
            # this seat says go; the other plays on, and now knows it
            got = touched(mine, theirs, policy, series, history, count, 1 - turn, last, 1,
                          flush, cache, sensitive)
        else:
            award = 0.0 if last < 0 else (PER_GO if last == 0 else -PER_GO)
            nxt = 1 - last if hands[1 - last] else last
            value, mark = touched(mine, theirs, policy, (), history, 0, nxt, -1, 0, flush,
                                  cache, sensitive)
            got = (award + value, mark)
        cache[key] = got
        return got

    opp_left = len(hands[1 - turn])
    ranks, spread = policy(turn, hands[turn], series, count, opp_left, flush[turn], said_go)
    mark = 0
    if sensitive is not None and sensitive(turn, hands[turn], series, count, opp_left, said_go):
        mark = 1 << turn
    value = 0.0
    for rank, chance in zip(ranks, spread):
        if chance <= 0.0:
            continue
        scored = lay_points(series, rank)
        after = ((drop(mine, rank), theirs) if turn == 0 else (mine, drop(theirs, rank)))
        total = count + PIPS[rank]
        signed = scored if turn == 0 else -scored
        if total == MAX_COUNT:
            nxt = 1 - turn if after[1 - turn] else turn
            rest, below = ((0.0, 0) if not after[0] and not after[1]
                           else touched(after[0], after[1], policy, (), history + (rank,), 0, nxt,
                                        -1, 0, flush, cache, sensitive))
        else:
            rest, below = touched(after[0], after[1], policy, series + (rank,), history + (rank,),
                                  total, 1 - turn, turn, said_go, flush, cache, sensitive)
        value += chance * (signed + rest)
        mark |= below
    got = (value, mark)
    cache[key] = got
    return got

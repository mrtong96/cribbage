"""
`delta_pegging` by ply, and the 4-ply head solve measured with it.

**The measure.** `delta[k]` is the gain from best responding at ply `k` alone, with everything else
-- including the acting seat's own other plies -- left frozen, reach-weighted over the belief priors.
That is exact per ply. Summing across plies is *not* exploitability, because deviations at different
plies interact; it is the decomposition Sec 6.9.3 reports, and it is what makes the two comparable.

At plies one and two the acting seat reaches its information set with probability one, so a one-step
deviation *is* a best response -- which is why those two entries reproduce `gap.py`'s exact head
solve to four decimals by a completely different computation.

**Nothing is sampled.** The gain is a maximum over actions of a belief-weighted value, and a maximum
of noisy estimates is biased upward: a 40,000-pair sample put the total at 2.33 points a hand against
a true 0.4079. Every keep pair carrying mass is enumerated, so the belief is exact.

**The head solve is fictitious play, because iterated best response is not a solve.** Replacing
plies 1-4 with the argmax at every information set, both seats at once, took `delta` *up* -- 0.4079
to 0.6063 in one round. That is the textbook failure: each seat best responds to the opponent it
just stopped facing, and both overshoot. `fictitious` instead best responds to the running *average*
of the opponent's play and averages its own, which converges in a zero-sum game.

Convergence is slow -- order one over the square root of the round count -- and a round here costs
about seven minutes, so what a handful of rounds gives is a trend, not a fixed point. The proper
answer wants the vector-form solve `head.py` uses at two plies, reading the depth-4 table as leaves.

Flush bits are zero throughout, matching this prototype's stated simplification: the variant-F table
carries the bit, but the prior over it depends on how the discard model treats flushes, which is a
separate measurement.
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from prototype.endgame import baseline, priors
from prototype.pegging_head import head as head_mod
from prototype.pegging_head import tail

PLIES = 8
HEAD = 4
KEPT = 4
CACHE_CAP = 6_000_000


def frozen(seat, hand, series, count, opp_left, flush, said_go):
    """`solved+pegging`, reading only the acting seat's own key."""
    return baseline.action_weights(seat, hand, series, count, opp_left, flush, said_go)


def infoset(turn, hand, series, count, last, said_go, laid):
    """
    What a solved head is allowed to condition on.

    Wider than `kernel.pack`'s key: the whole series rather than its last four cards, `last`, which
    decides who a go pays, and the cards each seat has already laid. All of it is face up, so a real
    player could use it; the trained table simply does not.

    `laid` matters only after a reset -- before one, the series plus the alternation already says who
    laid what -- but `head4` distinguishes those nodes, so dropping it here would measure a coarser
    policy than the one that was solved.
    """
    return (turn, hand, series, count, last, said_go, laid)


def _laid(mine, theirs):
    return 2 * KEPT - len(mine) - len(theirs)


def value(mine, theirs, series, count, turn, last, said_go, laid, head, cache, cold):
    """
    The differential to the pone, with `head` playing plies 1-4 and the trained model 5-8.

    Once four cards are down the continuation is the frozen tail, so it is handed straight to
    `tail.expected` and shares one memo across the whole sweep. Above that the recursion carries the
    head policy, and its memo is dropped whenever the head changes.
    """
    if _laid(mine, theirs) >= HEAD:
        return tail.expected(mine, theirs, frozen, series=series, count=count, turn=turn,
                             last=last, said_go=said_go, cache=cold)

    key = (mine, theirs, series, count, turn, last, said_go, laid)
    got = cache.get(key)
    if got is not None:
        return got

    hands = (mine, theirs)
    if not mine and not theirs:
        return 0.0 if last < 0 else (tail.PER_GO if last == 0 else -tail.PER_GO)

    options = tail.playable(hands[turn], count)
    if not options:
        if tail.playable(hands[1 - turn], count):
            out = value(mine, theirs, series, count, 1 - turn, last, 1, laid, head, cache, cold)
        else:
            award = 0.0 if last < 0 else (tail.PER_GO if last == 0 else -tail.PER_GO)
            nxt = 1 - last if hands[1 - last] else last
            out = award + value(mine, theirs, (), 0, nxt, -1, 0, laid, head, cache, cold)
        cache[key] = out
        return out

    ranks, spread = play(turn, hands[turn], series, count, last, said_go, laid, head)
    out = 0.0
    for rank, chance in zip(ranks, spread):
        if chance <= 0.0:
            continue
        out += chance * step(mine, theirs, series, count, turn, last, said_go, laid, rank,
                             head, cache, cold)
    cache[key] = out
    return out


def step(mine, theirs, series, count, turn, last, said_go, laid, rank, head, cache, cold):
    """The value of laying `rank` here, everything after it played by `head` then the frozen tail."""
    hands = (mine, theirs)
    after = ((tail.drop(mine, rank), theirs) if turn == 0 else (mine, tail.drop(theirs, rank)))
    got = tail.lay_points(series, rank)
    signed = got if turn == 0 else -got
    total = count + tail.PIPS[rank]
    grew = list(laid)
    grew[turn] = tuple(sorted(laid[turn] + (rank,)))
    grew = (grew[0], grew[1])
    if total == tail.MAX_COUNT:
        nxt = 1 - turn if after[1 - turn] else turn
        rest = (0.0 if not after[0] and not after[1]
                else value(after[0], after[1], (), 0, nxt, -1, 0, grew, head, cache, cold))
    else:
        rest = value(after[0], after[1], series + (rank,), total, 1 - turn, turn, said_go,
                     grew, head, cache, cold)
    return signed + rest


def play(turn, hand, series, count, last, said_go, laid, head):
    """
    What the current policy does here: the solved head inside the window, the model outside it.

    A head entry is a mixture over cards, not a single card -- both fictitious play and a CFR average
    are mixed, even where every response averaged into them was pure.
    """
    opp_left = KEPT - len(laid[1 - turn])
    if head is not None and len(laid[0]) + len(laid[1]) < HEAD:
        legal = tail.playable(hand, count)
        if len(set(legal)) > 1:
            mix = head.get(infoset(turn, hand, series, count, last, said_go, laid))
            if mix is not None:
                return mix
    return frozen(turn, hand, series, count, opp_left, 0, said_go)


def sweep(head=None, verbose=True):
    """
    One forward pass over every keep pair, scoring every decision on the way.

    Returns `(delta, reach, best)` -- the per-ply gains, the mass that passed through a real choice
    at each ply, and the argmax card at every information set inside the head window.
    """
    weights = head_mod.joint()
    keeps = priors.keep_ranks()
    live = np.argwhere(weights > 0)
    if verbose:
        print(f'{len(live):,} keep pairs', flush=True)

    totals = [defaultdict(lambda: defaultdict(float)) for _ in range(PLIES + 1)]
    played = [defaultdict(float) for _ in range(PLIES + 1)]
    reach = np.zeros(PLIES + 1)
    forced = np.zeros(PLIES + 1)
    cold: dict = {}
    warm: dict = {}
    started = time.perf_counter()

    for done, (i, j) in enumerate(live):
        if verbose and done and done % 400_000 == 0:
            spent = time.perf_counter() - started
            print(f'  {done:,}/{len(live):,}  {spent:>5.0f}s '
                  f'(eta {spent / done * (len(live) - done):>5.0f}s)', flush=True)
        stack = [(tuple(sorted(keeps[i])), tuple(sorted(keeps[j])), (), 0, 0, -1, 0, ((), ()),
                  float(weights[i, j]))]
        while stack:
            mine, theirs, series, count, turn, last, said_go, laid, mass = stack.pop()
            down = len(laid[0]) + len(laid[1])
            if not mine and not theirs:
                continue
            hands = (mine, theirs)
            options = tail.playable(hands[turn], count)
            if not options:
                if tail.playable(hands[1 - turn], count):
                    stack.append((mine, theirs, series, count, 1 - turn, last, 1, laid, mass))
                    continue
                if last < 0:
                    continue
                nxt = 1 - last if hands[1 - last] else last
                stack.append((mine, theirs, (), 0, nxt, -1, 0, laid, mass))
                continue

            ply = down + 1
            legal = sorted(set(options))
            ranks, spread = play(turn, hands[turn], series, count, last, said_go, laid, head)
            choose = len(legal) > 1
            if choose:
                reach[ply] += mass
                key = infoset(turn, hands[turn], series, count, last, said_go, laid)
                bucket = totals[ply][key]
            else:
                forced[ply] += mass

            spread = dict(zip(ranks, spread))
            for rank in legal:
                chance = spread.get(rank, 0.0)
                if choose:
                    got = step(mine, theirs, series, count, turn, last, said_go, laid, rank,
                               head, warm, cold)
                    own = got if turn == 0 else -got
                    bucket[rank] += mass * own
                    if chance > 0.0:
                        played[ply][key] += mass * chance * own
                if chance <= 0.0:
                    continue
                after = ((tail.drop(mine, rank), theirs) if turn == 0
                         else (mine, tail.drop(theirs, rank)))
                total = count + tail.PIPS[rank]
                grew = list(laid)
                grew[turn] = tuple(sorted(laid[turn] + (rank,)))
                grew = (grew[0], grew[1])
                if total == tail.MAX_COUNT:
                    nxt = 1 - turn if after[1 - turn] else turn
                    stack.append((after[0], after[1], (), 0, nxt, -1, 0, grew, mass * chance))
                else:
                    stack.append((after[0], after[1], series + (rank,), total, 1 - turn, turn,
                                  said_go, grew, mass * chance))
            if len(cold) > CACHE_CAP:
                cold.clear()
            if len(warm) > CACHE_CAP:
                warm.clear()

    delta = np.zeros(PLIES + 1)
    best: dict = {}
    for ply in range(1, PLIES + 1):
        for key, bucket in totals[ply].items():
            pick = max(bucket, key=bucket.get)
            delta[ply] += bucket[pick] - played[ply][key]
            if ply <= HEAD:
                best[key] = pick
    return delta, reach, forced, best, [len(t) for t in totals]


def report(delta, reach, forced, sets, label):
    print(f'\n{label}')
    print(f'{"ply":>4} {"seat":>7} {"decisions":>11} {"forced":>8} {"info sets":>11} '
          f'{"delta":>9} {"per decision":>13}')
    for ply in range(1, PLIES + 1):
        seat = 'pone' if ply % 2 else 'dealer'
        per = delta[ply] / reach[ply] if reach[ply] > 0 else 0.0
        print(f'{ply:>4} {seat:>7} {reach[ply]:>11.4f} {forced[ply]:>8.4f} {sets[ply]:>11,} '
              f'{delta[ply]:>9.4f} {per:>13.4f}')
    inside = delta[1:HEAD + 1].sum()
    outside = delta[HEAD + 1:].sum()
    print(f'  plies 1-{HEAD} {inside:>8.4f}   plies {HEAD + 1}-8 {outside:>8.4f}   '
          f'total {delta.sum():.4f}')
    return delta.sum()


def fictitious(rounds=8):
    """
    Fictitious play at plies 1-4: best respond to the average, then average yourself in.

    `delta` is reported against the average strategy each round, which is the thing that converges.
    An information set the round never reached keeps the mixture it had, since nothing was learned
    about it.
    """
    delta, reach, forced, best, sets = sweep()
    report(delta, reach, forced, sets, 'solved+pegging, frozen everywhere')
    trail = [delta.copy()]

    average: dict = {}
    counts: dict = {}
    for round_no in range(1, rounds + 1):
        for key, pick in best.items():
            seen = counts.get(key, 0)
            ranks, weights = average.get(key, ((), ()))
            scaled = {rank: weight * seen for rank, weight in zip(ranks, weights)}
            scaled[pick] = scaled.get(pick, 0.0) + 1.0
            live = [(rank, weight / (seen + 1)) for rank, weight in scaled.items() if weight > 0.0]
            average[key] = (tuple(r for r, _ in live), tuple(w for _, w in live))
            counts[key] = seen + 1

        started = time.perf_counter()
        delta, reach, forced, best, sets = sweep(head=average)
        report(delta, reach, forced, sets,
               f'fictitious play round {round_no}, {len(average):,} information sets averaged '
               f'({time.perf_counter() - started:.0f}s)')
        trail.append(delta.copy())
    return trail


if True:                                   # kept as the entry point name used below
    solve = fictitious


if __name__ == '__main__':
    fictitious()

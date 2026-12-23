"""
The tail value after two plies, tabulated once so the head solve can read it.

A head that solves plies 1-2 needs a number for everything after them, and that number depends on
more than the two holdings: the lead and the response are already down, so they set the count and
give a run something to build on. The table is therefore indexed by

    [lead, response, pone's three, dealer's three]

which is 13 x 13 x 455 x 455 — 35M values, 140 MB at single precision.

**Every value is an expectation over `solved+pegging`, not a minimax.** Neither side is shown the
other's cards; each reads only its own information set. That is the only reading worth having
(a clairvoyant tail bounds nothing a strategy could reach), and it is why this is a *frozen tail*
rather than a solved one — the head is what gets solved, and the leak at the seam is what the
experiment measures.

**The memo is cleared between slices, deliberately.** `tail.expected` keys on the whole series, so
two slices share no states at all; carrying one memo across all 169 would grow to a quarter of a
billion entries and buy nothing. Cleared per slice it stays near two million, and the cost is the
same.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from prototype.endgame import baseline
from prototype.pegging_head import tail
from version_4.src.rules.cards import RANKS

NUM_RANKS = len(RANKS)
ARTIFACT = 'prototype/pegging_head/tail_after_two.npy'


def trained(seat, hand, series, count, opp_left, flush, said_go):
    """`solved+pegging`, reading only the acting seat's own key."""
    return baseline.action_weights(seat, hand, series, count, opp_left, flush, said_go)


def three_card_hands():
    """The 455 three-card rank multisets, and where each sits in the table."""
    from itertools import combinations_with_replacement

    hands = list(combinations_with_replacement(range(NUM_RANKS), 3))
    return hands, {hand: index for index, hand in enumerate(hands)}


def feasible(pone, dealer, lead, response):
    """A deck holds four of each rank, and the two cards already laid count against that."""
    used = Counter(pone) + Counter(dealer) + Counter((lead, response))
    return all(count <= 4 for count in used.values())


def build(policy=None, verbose: bool = True) -> np.ndarray:
    """
    `[lead, response, pone, dealer]` of the differential to the pone from ply three onward.

    Unreachable combinations are left as NaN rather than zero — zero is a legitimate value here, and
    a caller that read one by accident would get a plausible number instead of an error.
    """
    policy = trained if policy is None else policy
    hands, index = three_card_hands()
    out = np.full((NUM_RANKS, NUM_RANKS, len(hands), len(hands)), np.nan, dtype=np.float32)

    started = time.perf_counter()
    for lead in range(NUM_RANKS):
        for response in range(NUM_RANKS):
            if Counter((lead, response))[lead] > 4:
                continue
            count = tail.PIPS[lead] + tail.PIPS[response]
            series = (lead, response)
            cache: dict = {}
            for mine in hands:
                row = out[lead, response, index[mine]]
                for theirs in hands:
                    if not feasible(mine, theirs, lead, response):
                        continue
                    # the pone leads and the dealer answered, so it is the pone to act again
                    row[index[theirs]] = tail.expected(
                        mine, theirs, policy, series=series, count=count, turn=0, last=1,
                        cache=cache)
        if verbose:
            done = time.perf_counter() - started
            share = (lead + 1) / NUM_RANKS
            print(f'  lead {lead + 1}/{NUM_RANKS}  {done:>5.0f}s  '
                  f'(eta {done / share - done:>4.0f}s)', flush=True)
    return out


def load(path: str = ARTIFACT) -> np.ndarray:
    return np.load(path)


if __name__ == '__main__':
    values = build()
    np.save(ARTIFACT, values)
    filled = np.isfinite(values)
    print(f'\n{filled.sum():,} of {values.size:,} cells filled ({filled.mean():.1%})')
    print(f'value range {np.nanmin(values):+.2f} to {np.nanmax(values):+.2f}, '
          f'mean {np.nanmean(values):+.3f}')

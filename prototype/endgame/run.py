"""
`epsilon` at 120-120, against a genuine optimum.

Every earlier reading (DESIGN.md §6.2.1) came from a sampled estimator and held the pegging model
fixed. This one holds nothing fixed: the play is solved exactly, the discard is chosen over the
solved values, and the opponent is `solved+pegging` reproduced decision for decision.

**The value is a table, and that is what makes it affordable.** `V(keep, flush, seat)` is all the
solver needs — the hero's own four cards and which seat they hold — so 2,535 classes times two
seats is 5,070 solves, not one per deal. The belief is therefore conditioned on the four cards kept
rather than the six dealt, which is the one approximation this file adds: the two cards thrown are
also unavailable to the opponent, and ignoring that slightly over-credits their holdings.

Three numbers per deal, and the gap between them is the point:

    V_base   the value of the keep `solved+pegging` throws to, playing its own table
    V_play   the same keep, played by the best response      -> what better *pegging* is worth
    V_best   the best keep, played by the best response      -> what better *everything* is worth
"""
from __future__ import annotations

import time

import numpy as np

from prototype.endgame import priors, solve
from version_4.src.discard.nodes import nodes
from version_4.src.discard.serving import throw_distribution
from version_4.src.rules.seats import Seat

SEATS = (Seat.PONE, Seat.DEALER)


def table(verbose: bool = True):
    """`(best, base)` — each `(keeps, 2 flush, 2 seats)` of `P(this seat takes the first point)`."""
    ranks = priors.keep_ranks()
    best = np.full((len(ranks), 2, 2), np.nan)
    base = np.full((len(ranks), 2, 2), np.nan)

    started = time.perf_counter()
    for index, keep in enumerate(ranks):
        flushable = (1,) if len(set(keep)) == 4 else ()
        for slot, seat in enumerate(SEATS):
            against = priors.belief(keep, SEATS[1 - slot])
            for flush in (0,) + flushable:
                best[index, flush, slot] = solve.walk(slot, keep, flush, against, optimise=True)
                base[index, flush, slot] = solve.walk(slot, keep, flush, against, optimise=False)
        if verbose and (index + 1) % 200 == 0:
            done = time.perf_counter() - started
            print(f'  {index + 1:,}/{len(ranks):,} keeps  {done:.0f}s  '
                  f'(eta {done / (index + 1) * (len(ranks) - index - 1):.0f}s)', flush=True)
    return best, base


def epsilon(best: np.ndarray, base: np.ndarray):
    """
    Average the per-deal gaps over every six-card node, weighted as the deal actually falls.

    A node's fifteen throws each name a keep; `solved+pegging` picks one of them, and the best
    response picks the one with the highest solved value.
    """
    held = nodes()
    cumulative = throw_distribution(0.0)
    weight = held.weight.astype(np.float64)
    weight = weight / weight.sum()
    keeps = held.keep_index.astype(np.intp)
    flush = held.keep_flush.astype(np.intp)

    out = {}
    for slot, seat in enumerate(SEATS):
        chosen = np.argmax(np.diff(cumulative[slot], axis=1, prepend=0.0), axis=1)
        rows = np.arange(len(keeps))
        mine = keeps[rows, chosen], flush[rows, chosen]

        value_base = base[mine[0], mine[1], slot]
        value_play = best[mine[0], mine[1], slot]
        every = best[keeps, flush, slot]
        value_best = np.nanmax(every, axis=1)

        out[seat] = {
            'base': float(weight @ value_base),
            'play': float(weight @ value_play),
            'best': float(weight @ value_best),
        }
    return out


if __name__ == '__main__':
    print('solving every keep class, both seats...')
    solved_best, solved_base = table()
    np.savez_compressed('prototype/endgame/values.npz', best=solved_best, base=solved_base)

    print('\naveraging over the deal distribution...\n')
    result = epsilon(solved_best, solved_base)
    print(f'{"seat":>8} {"V_base":>9} {"V_play":>9} {"V_best":>9} '
          f'{"eps(play)":>10} {"eps(total)":>11}')
    for seat, row in result.items():
        print(f'{seat.name:>8} {row["base"]:>9.4f} {row["play"]:>9.4f} {row["best"]:>9.4f} '
              f'{row["play"] - row["base"]:>10.4f} {row["best"] - row["base"]:>11.4f}')
    print('\n  eps(play)  = better pegging, same discard')
    print('  eps(total) = better pegging and a discard chosen over the solved values')
    print('  both are exploitability against solved+pegging, not an equilibrium gain')

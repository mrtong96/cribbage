"""
The show, readable (DESIGN.md §3.3, §6.5).

The readable face of `jit/show.py`. Everything here converts cards to an array and calls a kernel;
nothing restates a rule, so `breakdown` itemising what `score` totals stays arithmetic within one
implementation rather than an agreement between two.
"""
import numpy as np

from version_6.src.jit import show as kernel
from version_6.src.rules.size import Size


def _ready(cards, starter: int, size: Size):
    """The arrays the kernels want, from the cards a caller has."""
    if len(cards) != size.kept:
        raise ValueError(f'a show counts {size.kept} cards, got {len(cards)}')
    held = np.asarray(cards, dtype=np.int64)
    if starter in held.tolist():
        raise ValueError('the starter cannot also be held')
    counts, ranks = kernel.scratch_of(size)
    return held, counts, ranks


def score(cards, starter: int, size: Size, is_crib: bool = False) -> int:
    """What `cards` count with `starter`."""
    held, counts, ranks = _ready(cards, starter, size)
    return int(kernel.score(held, len(cards), starter, kernel.awards.rules_of(size),
                            counts, ranks, is_crib))


def breakdown(cards, starter: int, size: Size, is_crib: bool = False) -> dict:
    """
    What `score` totals, itemised by rule.

    Reads the same kernels `score` sums, so the parts cannot disagree with the whole -- which is
    what makes this safe to show a player who is learning why a hand counts what it counts.
    """
    held, counts, ranks = _ready(cards, starter, size)
    rules = kernel.awards.rules_of(size)
    for i, one in enumerate(cards):
        ranks[i] = one // size.suits
    ranks[len(cards)] = starter // size.suits
    kernel.tally(ranks, len(cards) + 1, counts)
    got = {'fifteens': int(kernel.fifteens(ranks, len(cards) + 1, rules)),
           'pairs': int(kernel.pairs(counts, rules)),
           'runs': int(kernel.runs(counts, rules)),
           'flush': int(kernel.flush(held, len(cards), starter, rules, is_crib)),
           'nobs': int(kernel.nobs(held, len(cards), starter, rules))}
    got['total'] = sum(got.values())
    return got


def against_every_starter(cards, size: Size, is_crib: bool = False) -> np.ndarray:
    """
    What `cards` count against each starter it allows, indexed by card. `-1` where it is held.

    One call rather than one a starter, which is what makes building a show table affordable.
    """
    held, counts, ranks = _ready(cards, -1, size)
    out = np.zeros(size.deck, dtype=np.int64)
    kernel.against_every_starter(held, len(cards), kernel.awards.rules_of(size),
                                 counts, ranks, is_crib, out)
    return out

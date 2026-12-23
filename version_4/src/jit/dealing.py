"""
Dealing cards and drawing a discard, compiled (DESIGN.md §10.1, §10.1.1).

Two hot loops need the same opening moves: the pegging trainer plays a billion hands to fit a
table (§9.3), and the histogram estimator plays millions to fit `K` (§7.1.3). Both begin by
dealing off one deck, folding each six-card hand to its node, and letting stage 1 throw. Only what
they do afterwards differs — the trainer wants the keep's *class*, the estimator wants the actual
cards — so the opening belongs here rather than in each.

**Cards come off one deck, and that is the whole point of `shuffle`.** §10.1.1 records the
alternative and why it failed: drawing each seat's keep independently from stage 1's marginals and
rejecting infeasible pairs enforces *feasibility* but not the *conditional*. Measured on real
deals, a pone holding no kings sat opposite a dealer averaging 0.52 kings and one holding two or
more sat opposite 0.26; the rejection sampler reproduced almost none of that. A partial
Fisher-Yates over a single deck is exact by construction and needs no correction.

**A discard is drawn from a distribution, never taken as an argmax.** §2.4 records that v3's
regret-matching experiments found mixed strategies genuinely exist at a minority of information
sets, and §5.7 keeps that machinery in scope. `draw_throw` therefore samples a cumulative table;
a greedy policy is the degenerate case where one entry carries all the mass, and supporting a
mixed one later costs nothing here.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from version_4.src.jit.ranking import colex_rank
from version_4.src.jit.sorting import insertion_sort


@njit(cache=True, inline='always')
def shuffle(deck, count):
    """
    Partial Fisher-Yates: the first `count` entries become a uniform draw without replacement.

    Partial because a hand needs thirteen cards of fifty-two and shuffling the rest is waste.
    """
    size = len(deck)
    for slot in range(count):
        pick = slot + np.int64(np.random.random() * (size - slot))
        deck[slot], deck[pick] = deck[pick], deck[slot]


@njit(cache=True, inline='always')
def take(deck, offset, six, count):
    """Copy `count` cards out of a dealt deck and sort them, which every lookup below assumes."""
    for slot in range(count):
        six[slot] = deck[offset + slot]
    insertion_sort(six, count)


@njit(cache=True, inline='always')
def draw_throw(six, count, node_of, throw_cdf, choose, seat):
    """
    Fold a **sorted** six-card hand to its node and draw the throw stage 1 would make.

    Returns `(node, slot)` where `slot` indexes the fifteen throws in *canonical* coordinates —
    the frame the node table is written in. A caller that needs physical cards maps it through
    `nodes.deal_to_rotation`; one that only needs the keep's class can index the node tables
    directly and skip that entirely.
    """
    node = node_of[colex_rank(six, choose, count)]
    options = throw_cdf.shape[2]
    draw = np.random.random() * throw_cdf[seat, node, options - 1]
    for slot in range(options):
        if draw <= throw_cdf[seat, node, slot]:
            return node, slot
    return node, options - 1


@njit(cache=True)
def seed(value):
    """
    Seed the compiled generator.

    Numba keeps its own random state: `np.random.seed` called from Python leaves it untouched, so a
    caller that seeds from outside gets a *different* run each time while appearing to be
    reproducible. §7.3.4 asks for reproducibility, and this is the only way a compiled loop gets it.
    """
    np.random.seed(value)

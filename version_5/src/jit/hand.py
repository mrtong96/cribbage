"""
One hand's award sequence, and who crossed first (DESIGN.md §3.4, §5.3, §5.6).

**This is the leaf operation the solver needs, not a convenience for the driver.** §5.6 says a point
pair cannot decide a hand near the target, because when both players would cross the winner is
whoever crossed *first* -- so the thing a solver evaluates at a leaf is exactly this: take a board,
walk an ordered award sequence, and report where it ended. Putting the order in a readable wrapper
and a copy of it in a kernel is how version_4 ended up with an `ambiguous` mass and a `credit`
parameter to split the cases its leaf could not resolve (§10.3).

`resolve` assembles §5.3's order and walks it:

| # | event | scores |
| --- | --- | --- |
| 2 | his heels, if the starter is a jack | 2, to the dealer |
| 3 | the play | pegs, in the order they were earned |
| 4 | the pone's show | to the pone |
| 5 | the dealer's show | to the dealer |
| 6 | the crib | to the dealer |

Events 0 and 1 -- the discard and the cut -- score nothing, so they cannot end a hand and do not
appear.

**The show totals arrive as inputs.** §3.3's scoring is computed once into a table and read
thereafter, so it stays plain Python; what has to be compiled is the *order*, because that is what
gets walked. A caller passes the three numbers and this decides what they mean.

**Playing on past a crossing is allowed and costs nothing.** A driver should stop asking for cards
once the game is over, but a *solver* evaluating a line may hand over the whole sequence: `resolve`
absorbs awards until somebody crosses and discards the rest, so the answer is the same either way.
That is what lets the play run to completion in one kernel and the crossing be decided in another.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from version_5.src.jit.play import POINTS, REASON, SEAT

#: the dealer's two for turning a jack. **Not nobs**, which is one for *holding* the jack of the
#: starter's suit and is scored at the show (§3.3). Two rules, two times, one card.
PER_HEELS = 2

#: reason codes continuing `play.REASONS`, so one sequence can hold awards from both
HEELS, SHOW, CRIB = 6, 7, 8
REASONS = ('fifteen', 'pair', 'run', 'limit', 'go', 'last card', 'heels', 'show', 'crib')

#: `shows` slots, in the order the rules count them (§3.3)
PONE_SHOW, DEALER_SHOW, CRIB_SHOW = 0, 1, 2
SHOW_SLOTS = 3

PONE, DEALER = 0, 1
NOBODY = -1


@njit(cache=True, inline='always')
def reached(score, target):
    """
    Whether one seat's score ends the game: the whole of §3.4's stopping rule, stated once.

    Trivial, and shared for a specific reason. A driver has to know when to stop asking for cards
    and a solver has to know where a line ended, so the test gets made in two places -- and §6.5
    does not exempt a rule for being short. If these drifted, the driver would stop asking at the
    wrong moment while `resolve` still produced a hand that looked entirely correct.
    """
    return score >= target


@njit(cache=True, inline='always')
def over(scores, target):
    """Whether either seat has crossed, for a caller that only needs to know whether to stop."""
    for seat in range(scores.shape[0]):
        if reached(scores[seat], target):
            return True
    return False


@njit(cache=True, inline='always')
def apply_heels(scores, heels):
    """
    §5.3's event 2: the dealer's two for turning a jack. Returns what was awarded.

    Who receives it and how much are both rules, and both were written twice -- once here and once
    where a driver tracked the live board to decide when to stop. One statement of it now.
    """
    if heels == 0:
        return 0
    scores[DEALER] += PER_HEELS
    return PER_HEELS


@njit(cache=True)
def sequence(heels, laid, laid_n, shows, out):
    """
    Assemble §5.3's award order into one array. **No board, and no crossing.**

    Separated from walking it because the two have different customers and the same order. A driver
    walks one board and stops; §6.4's leaf compiles the *same* sequence into a form that answers any
    board. §6.6 records version_4 having two inductions over this order for exactly that reason, and
    that the fix is one sequence rather than two walks that agree by inspection.

    Returns how many awards were written. Every award is written: nothing here knows what a target
    is, so nothing here can truncate.
    """
    n = 0

    if heels != 0:
        out[n, SEAT] = DEALER
        out[n, POINTS] = PER_HEELS
        out[n, REASON] = HEELS
        n += 1

    for i in range(laid_n):
        out[n, SEAT] = laid[i, SEAT]
        out[n, POINTS] = laid[i, POINTS]
        out[n, REASON] = laid[i, REASON]
        n += 1

    # The pone counts first, then the dealer's hand, then the dealer's crib. That order is what
    # lets the pone win before the dealer counts a hand that would have won (§3.4), and it is the
    # whole reason this is a sequence rather than a subtraction.
    for slot in range(SHOW_SLOTS):
        points = shows[slot]
        if points <= 0:
            continue
        out[n, SEAT] = PONE if slot == PONE_SHOW else DEALER
        out[n, POINTS] = points
        out[n, REASON] = SHOW if slot != CRIB_SHOW else CRIB
        n += 1

    return n


@njit(cache=True, inline='always')
def walk(scores, seq, n, target):
    """
    Apply an ordered sequence to a board, stopping the instant somebody crosses.

    Returns `(applied, winner)`. Awards after a crossing are not applied, because they did not
    happen: the hand stopped (§3.4).
    """
    for i in range(n):
        seat = seq[i, SEAT]
        scores[seat] += seq[i, POINTS]
        if reached(scores[seat], target):
            return i + 1, seat
    return n, NOBODY


@njit(cache=True)
def resolve(scores, heels, laid, laid_n, shows, target, out):
    """
    Assemble §5.3's order, walk it, and report who crossed first.

    Args:
        scores: `int64[2]` before the hand, by seat slot. Updated in place.
        heels: 1 if the starter was a jack, else 0.
        laid: `int64[n, 3]` awards from the play, in the order they were earned.
        shows: `int64[3]` -- the pone's hand, the dealer's hand, the crib.
        target: the score that ends the game.
        out: `int64[m, 3]` where the ordered sequence is written.

    Returns `(written, winner)`, with `winner` the seat slot that crossed or `NOBODY`. `written`
    counts only the awards that happened; `out` beyond that holds the rest of the sequence, which a
    caller must not read.
    """
    return walk(scores, out, sequence(heels, laid, laid_n, shows, out), target)


def room(size) -> int:
    """
    How many awards one hand can produce at most, so a caller can allocate `out` once.

    Every lay can score up to four times (§3.2's `MAX_AWARDS`), plus heels and the three counts.
    Generous rather than tight: an undersized buffer is a silent overwrite.
    """
    return 4 * 2 * size.kept + 1 + SHOW_SLOTS


def buffer(size) -> np.ndarray:
    """An `out` array with room for any hand at this size."""
    return np.zeros((room(size), 3), dtype=np.int64)

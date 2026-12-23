"""
One hand's award sequence, and who crossed first (DESIGN.md §3.4, §5.3, §5.6).

**This is the leaf operation the solver needs, not a convenience for the driver.** A point pair
cannot decide a hand near the target, because when both seats would cross the winner is whoever
crossed *first* -- so what a solver evaluates at a leaf is exactly this: take a board, walk an
ordered award sequence, and report where it ended. Putting the order in a readable wrapper and a
copy of it in a kernel is how a leaf acquires an "ambiguous" case it cannot resolve.

`resolve` assembles §5.3's order and walks it:

| # | event | scores |
| --- | --- | --- |
| 2 | his heels, if the starter is a jack | 2, to the dealer |
| 3 | the play | pegs, in the order they were earned |
| 4 | the pone's show | to the pone |
| 5 | the dealer's show | to the dealer |
| 6 | the crib | to the dealer |

Events 0 and 1 -- the discard and the cut -- score nothing, so they cannot end a hand and do not
appear. The last card is not an event here: it is one of the play's own awards, earned inside
event 3.

**The show totals arrive as inputs.** §3.3's scoring is computed once into a table and read
thereafter; what has to be compiled is the *order*, because that is what gets walked. A caller
passes the three numbers and this decides what they mean.

**Playing on past a crossing is allowed and costs nothing.** A driver should stop asking for cards
once the game is over, but a solver evaluating a line may hand over the whole sequence: `walk`
absorbs awards until somebody crosses and discards the rest, so the answer is the same either way.
"""
import numpy as np
from numba import njit

from version_6.src.jit.awards import (CRIB, HEELS, MAX_AWARDS, NOBODY, PER_HEELS, POINTS, REASON,
                                      SEAT, SHOW)

PONE, DEALER = range(2)

#: `shows` slots, in the order the rules count them (§3.3)
PONE_SHOW, DEALER_SHOW, CRIB_SHOW, SHOW_SLOTS = range(4)

#: what `resolve` writes: the two final scores, who crossed, and on which row
FINAL_PONE, FINAL_DEALER, WINNER, STOPPED, OUT_SLOTS = range(5)


def room(size) -> int:
    """How many award rows one hand can need: the heels, every lay's awards, and the three shows."""
    return 1 + 2 * size.kept * MAX_AWARDS + SHOW_SLOTS


def buffer(size) -> np.ndarray:
    """A row block one hand's sequence fits in, so a solver's loop allocates nothing."""
    return np.zeros((room(size), 3), dtype=np.int64)


@njit(cache=True, inline='always')
def reached(score, target):
    """Whether one seat's score ends the game. §3.4's stopping rule, stated once."""
    return score >= target


@njit(cache=True)
def sequence(heels, plays, n_plays, shows, out):
    """
    Assemble §5.3's order into `out`, and return how many rows.

    The play's rows are copied in the order they were earned. Their order *among themselves* is
    already right, because each lay's awards all go to the seat that laid it; what this fixes is the
    order between the play and everything around it.
    """
    n = 0
    if heels:
        out[n, SEAT] = DEALER
        out[n, POINTS] = PER_HEELS
        out[n, REASON] = HEELS
        n += 1
    for i in range(n_plays):
        out[n, SEAT] = plays[i, SEAT]
        out[n, POINTS] = plays[i, POINTS]
        out[n, REASON] = plays[i, REASON]
        n += 1
    for seat, slot in ((PONE, PONE_SHOW), (DEALER, DEALER_SHOW), (DEALER, CRIB_SHOW)):
        out[n, SEAT] = seat
        out[n, POINTS] = shows[slot]
        out[n, REASON] = CRIB if slot == CRIB_SHOW else SHOW
        n += 1
    return n


@njit(cache=True)
def walk(rows, n, pone, dealer, need0, need1, out):
    """
    Apply `rows[:n]` in order from the board `(pone, dealer)` until a seat reaches what it needs.

    Writes the two final scores, the crossing seat (`NOBODY` where neither crossed) and the row it
    happened on. Rows after a crossing are discarded rather than applied, which is the whole of
    §5.6: the totals come out the same if you sum them all, and who crossed first does not.

    **One need per seat, not one target.** A window is built without a board (§4.3b), so `paid`
    counts from zero and the board enters as a shift of the indices -- which shifts the two seats
    by different amounts and makes the threshold a pair. A driver scoring real scores passes the
    target twice; a solver passes `boundary.needs_at`. A single number is right at `(0, 0)` and at
    no other board, so the general form is the one that is written down.

    **A board that has already crossed is one of those cases**, not an odd input: the play ends
    hands too (§4.3i), so a caller walking the shows on from where the play left off can hand in
    a board that is already a win.

    **This is the only statement of the stopping rule.** `jit/line.walked` walks a packed line and
    `jit/tail._paid_until` walks an award block; both reach it through here rather than restating
    it, because a leaf that disagrees with its own driver about who won is §5.6's defect and the
    reason `rules/hand.py` refuses to assemble the order a second time.
    """
    out[FINAL_PONE] = pone
    out[FINAL_DEALER] = dealer
    out[WINNER] = NOBODY
    out[STOPPED] = n
    #: a board handed in already decided. The play can end a hand (§4.3i), so what it leaves
    #: behind is sometimes a win rather than a position, and applying a show to one would score
    #: points nobody was there to earn
    if reached(pone, need0):
        out[WINNER] = PONE
        out[STOPPED] = 0
        return
    if reached(dealer, need1):
        out[WINNER] = DEALER
        out[STOPPED] = 0
        return
    for i in range(n):
        if rows[i, SEAT] == PONE:
            out[FINAL_PONE] += rows[i, POINTS]
        else:
            out[FINAL_DEALER] += rows[i, POINTS]
        if reached(out[FINAL_PONE], need0):
            out[WINNER] = PONE
            out[STOPPED] = i
            return
        if reached(out[FINAL_DEALER], need1):
            out[WINNER] = DEALER
            out[STOPPED] = i
            return


@njit(cache=True)
def resolve(heels, plays, n_plays, shows, pone, dealer, target, rows, out):
    """Assemble §5.3's order and walk it. One call, so the order cannot be assembled twice."""
    n = sequence(heels, plays, n_plays, shows, rows)
    walk(rows, n, pone, dealer, target, target, out)
    return n


@njit(cache=True)
def ladder(rows, n, out):
    """
    The dealer's total at the moment the pone first reached each score. Returns the two totals.

    **One hand's answer to the race from every board at once** (§5.6). `walk` resolves one board
    and a caller asking about fourteen thousand of them would walk the same rows fourteen thousand
    times; this walks them once. When the pone needs `x` and the dealer needs `y` and both get
    there, the pone was first exactly when `out[x] < y` -- it had not yet been reached at the
    moment the pone arrived -- so the whole crossing question becomes one comparison per board.

    `out` is indexed by the pone's score and so is as long as the pone can reach; entries above
    that are never read, because a board the pone cannot reach from is not one where both crossed.
    Entries at scores the pone passes *through* without stopping on carry the same dealer total as
    the award that passed them, which is what makes the lookup exact for a need of any size.
    """
    pone = 0
    dealer = 0
    out[0] = 0
    for i in range(n):
        if rows[i, SEAT] == PONE:
            step = rows[i, POINTS]
            for k in range(pone + 1, min(pone + step + 1, out.shape[0])):
                out[k] = dealer
            pone += step
        else:
            dealer += rows[i, POINTS]
    for k in range(min(pone + 1, out.shape[0]), out.shape[0]):
        out[k] = dealer
    return pone, dealer

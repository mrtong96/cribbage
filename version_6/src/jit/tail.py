"""
The ply-5 and ply-6 solve, compiled (DESIGN.md §4.1, §8's M9).

`model/ply6.py` and `model/ply5.py` state these in the shape that reads clearly, through `Play`
objects and `Award` tuples. This is the same walk over the kernels' three arrays, for the passes
that run over hundreds of millions of cells.

**Measured before it was written.** M7 broke the Python walk into its parts -- 38.8 us a cell, of
which 17.9 us is `Play` copies and award tuples and the rest is loop machinery around kernels that
were already compiled -- and put the ceiling at about **9x**. Writing it without that number would
have been guessing at whether it was worth the second implementation.

**Which is what this is: a second implementation, allowed because §6.5 is about *rules*.** The
rules live in `jit/play.py` and both walks call them; what differs is the bookkeeping around the
walk. `tests/model/test_ply6.py` holds them to the same answers over every holding at the reduced
sizes, so a divergence is a test failure rather than a silent drift.

**Depth is bounded and small**, which is what makes an explicit stack simpler than recursion: at
ply five four cards remain, so the walk is at most four lays deep and the stack is sized by `kept`.

**One walk and not two.** There was a second, `exact_value`, which carried the pone's differential
and maximised it -- correct only while the objective was affine, and a whole minimax restated to
say so. `exact_pair` under `boundary.affine_utility` is that number, so the differential is a
*reading* of this walk rather than a walk of its own (§4.3), and `model/ply6.exact_value` is the
readable statement of the same reading.
"""
import numpy as np
from numba import njit

from version_6.src.jit import awards as tariff
from version_6.src.jit import hand as order
from version_6.src.jit import play as kernel


def scratch_pair(size):
    """
    Everything one `exact_pair` walk needs, allocated once and reused by every cell in a pass.

    Nine arrays, in the order the walk takes them. The first five are the **position stacked by
    depth** -- hands, series, state, the playable ranks a level found, and the award block a
    settle or a lay filled -- so a branch snapshots into its own level rather than copying arrays
    per node, which is where the `Play` version spends 46% of its time. The last four are the
    per-level bookkeeping a **pair** walk carries and a differential walk did not: what the lay
    entering this level paid (`gained`), what settling it paid (`banked`), the best pair found
    below (`best`), and that pair's utility (`mark`).

    **The three pair blocks are `(depth, 2)` because a pair is two seats.** They hold what was
    earned, never where the board stands, so nothing widens them -- `runs`, which does carry the
    board, is allocated inside the walk against this stack's own depth.

    **`2 * kept + 1` levels is exact and not generous.** A lay writes `depth + 1` before stepping
    into it, so a walk entered at the root touches row `2 * kept` and no further. The tabulate
    enters three rows from the bottom and never sees the rest; the root entry is the oracle's
    (§4.3m), and it is the one that needs every row. `tests/jit/test_tail.py` reaches them rather
    than inferring them from this arithmetic.
    """
    depth = 2 * size.kept + 1
    return (np.zeros((depth, 2, size.kept), dtype=np.int64),
            np.zeros((depth, 2 * size.kept), dtype=np.int64),
            np.zeros((depth, kernel.STATE_SLOTS), dtype=np.int64),
            np.zeros((depth, size.ranks), dtype=np.int64),
            np.zeros((depth, tariff.MAX_AWARDS, 3), dtype=np.int64),
            np.zeros((depth, 2), dtype=np.int64),
            np.zeros((depth, 2), dtype=np.int64),
            np.zeros((depth, 2), dtype=np.int64),
            np.zeros(depth, dtype=np.float64))


@njit(cache=True, inline='always')
def _paid_both(block, n, out):
    """What a block of awards pays each seat, as a pair rather than as a difference."""
    out[0] = 0
    out[1] = 0
    for i in range(n):
        out[block[i, tariff.SEAT]] += block[i, tariff.POINTS]


@njit(cache=True, inline='always')
def _paid_until(block, n, base0, base1, need0, need1, seen, out):
    """
    The same, stopping the moment a seat reaches what it needs. Says whether one did.

    Award by award rather than summed, because a block can carry several and the hand ends at
    the first one that crosses -- the rest of that block is never earned either.

    **Through `jit/hand.walk`, which is the one statement of that rule.** This is the innermost
    loop in the tabulate and the obvious place to write the three lines again; `jit/line.walked`
    and `model/ply6.absorbed` reach the same function from the packed form and from the readable
    one, so all four representations of a play's awards stop in the same place by construction
    rather than by four tests agreeing. Measured at the `NARROW` tabulate, which is what this
    loop is: 307.2 s delegating against 311.8 s with a copy of its own, so the call is free.
    """
    order.walk(block, n, base0, base1, need0, need1, seen)
    out[0] = seen[order.FINAL_PONE] - base0
    out[1] = seen[order.FINAL_DEALER] - base1
    return seen[order.WINNER] != tariff.NOBODY


@njit(cache=True)
def exact_pair(hands, series, state, rules, utility, base0, base1, need0, need1, out,
               stack_h, stack_s, stack_st, acts, block, gained, banked, best, mark):
    """
    The point **pair** the rest of the play yields, under whatever `utility` ranks outcomes.

    **The only walk here**, and the reason there is no longer a second one: carrying the pone's
    differential and maximising it is the right branch only while the objective is affine. Each
    seat's points are carried separately and a choice is settled by
    `utility[pone points, dealer points]` -- so an objective that cares about the board, where two
    points to the pone and two to the dealer is not the same as neither scoring, picks what it
    actually prefers, and the differential is what this returns under a differential table.

    `utility` is indexed by each seat's running total, and `base0`/`base1` are what has already
    been paid before this walk starts -- the public record on the way to the node, and anything a
    caller laid before handing over. **Utility does not add the way points do**, so a caller cannot
    score a prefix separately and sum it; it passes the prefix in and lets every comparison here
    see the whole total. The pone maximises and the dealer minimises, which is the one place the
    seats differ.

    **That applies inside the walk too, which is what `runs` is for.** A choice at depth three is
    made on what the whole line pays, not on what the subtree below it pays -- the lays between
    the root and that node are as much a prefix as `base0` is, and leaving them out is the same
    mistake one level down. An affine table hides it, because a prefix shifts every sibling by the
    same amount and cancels in the comparison; a table that bends, or that reads a crossing, does
    not. `runs[depth]` is the total paid from the board down to and including this level's settle,
    which is all the prefix a comparison needs: the order the points arrived in is already spent.

    **The walk stops where a seat reaches what it needs.** A hand ends there and the rest of the
    play is never earned, so a line that crosses pays what it had paid and nothing after --
    which is why `runs` has to be carried down rather than reconstructed on the way up. Pass a
    need nothing can reach to play every line out, which is the EV model's reading of the game.

    **One need per seat, because the two are not at the same score.** `utility` is indexed by
    what each seat has scored *here*, and a window is built without a board (§4.3b), so the
    board enters as a shift of the table's indices and the seats are shifted by different
    amounts. `need0` is what the pone still needs from this walk, `need1` the dealer's -- which
    is the same thing the table's own thresholds say, stated where the walk can stop on it.

    Writes the pair into `out` and returns its utility.
    """
    stack_h[0] = hands
    stack_s[0] = series
    stack_st[0] = state

    depth = 0
    counts = np.zeros(stack_h.shape[0], dtype=np.int64)
    taken = np.zeros(stack_h.shape[0], dtype=np.int64)
    found = np.zeros(stack_h.shape[0], dtype=np.int64)
    pair = np.zeros(2, dtype=np.int64)
    #: where `hand.walk` writes, so the stopping rule is called rather than restated
    seen = np.zeros(order.OUT_SLOTS, dtype=np.int64)
    #: the board as of this level: the base, every lay down to here, and this level's settle
    runs = np.zeros((stack_h.shape[0], 2), dtype=np.int64)
    runs[0, 0] = base0
    runs[0, 1] = base1
    #: whether the lay that entered this level ended the hand, so the level never acts
    over = np.zeros(stack_h.shape[0], dtype=np.bool_)
    over[0] = base0 >= need0 or base1 >= need1

    counts[0] = -1
    while True:
        if counts[depth] < 0:
            if over[depth]:
                banked[depth, 0] = 0
                banked[depth, 1] = 0
                counts[depth] = 0
            else:
                crossed = _paid_until(block[depth],
                                      kernel.settle(stack_h[depth], stack_st[depth], rules,
                                                    block[depth]),
                                      runs[depth, 0], runs[depth, 1], need0, need1,
                                      seen, pair)
                banked[depth, 0] = pair[0]
                banked[depth, 1] = pair[1]
                runs[depth, 0] += pair[0]
                runs[depth, 1] += pair[1]
                if crossed or kernel.spent(stack_h[depth]):
                    counts[depth] = 0
                else:
                    seat = stack_st[depth][kernel.TURN]
                    counts[depth] = kernel.playable_ranks(stack_h[depth][seat],
                                                          stack_st[depth][kernel.TOTAL], rules,
                                                          acts[depth])
            taken[depth] = 0
            found[depth] = 0

        if taken[depth] >= counts[depth]:
            got0 = gained[depth, 0] + banked[depth, 0]
            got1 = gained[depth, 1] + banked[depth, 1]
            if found[depth]:
                got0 += best[depth, 0]
                got1 += best[depth, 1]
            if depth == 0:
                out[0] = got0
                out[1] = got1
                return utility[base0 + got0, base1 + got1]
            depth -= 1
            score = utility[runs[depth, 0] + got0, runs[depth, 1] + got1]
            seat = stack_st[depth][kernel.TURN]
            if found[depth] == 0 or (score > mark[depth] if seat == 0 else score < mark[depth]):
                mark[depth] = score
                best[depth, 0] = got0
                best[depth, 1] = got1
                found[depth] = 1
            continue

        seat = stack_st[depth][kernel.TURN]
        rank = acts[depth][taken[depth]]
        taken[depth] += 1
        stack_h[depth + 1] = stack_h[depth]
        stack_s[depth + 1] = stack_s[depth]
        stack_st[depth + 1] = stack_st[depth]
        slot = kernel.slot_of_rank(stack_h[depth + 1][seat], rank, rules[tariff.SUITS])
        crossed = _paid_until(block[depth + 1],
                              kernel.lay(stack_h[depth + 1], stack_s[depth + 1],
                                         stack_st[depth + 1], slot, rules, block[depth + 1]),
                              runs[depth, 0], runs[depth, 1], need0, need1, seen, pair)
        depth += 1
        gained[depth, 0] = pair[0]
        gained[depth, 1] = pair[1]
        runs[depth, 0] = runs[depth - 1, 0] + pair[0]
        runs[depth, 1] = runs[depth - 1, 1] + pair[1]
        over[depth] = crossed
        counts[depth] = -1

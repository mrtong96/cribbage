"""
The order-aware leaf: one hand's outcome, answering any board (DESIGN.md §5.6, §6.4).

§5.6: a point pair cannot decide a hand near the target, because when both players would cross the
winner is whoever crossed **first**. Two hands with identical `(points_h, points_v)` can have
different winners. This is the thing §5.6 calls "the single most expensive thing version_4 got
wrong": its leaf stored totals only, and retrofitting order cost a 980 MB side table, a four-ply
reach horizon and a sentinel for "never" -- and it still fell back beyond that horizon.

**The representation is a ladder, and it is the whole of what order costs.** Walk §5.3's sequence
and record, for each `a`, how many points the *dealer* held at the moment the pone first reached `a`:

    ladder[a] = the dealer's running total when the pone's first reached `a`

Then for a board where the pone needs `need_p` and the dealer needs `need_d`:

    the pone crossed first  <=>  ladder[need_p] < need_d

which is `O(1)`, exact, and needs no sequence. It works because **awards are never simultaneous**:
each one goes to a single seat, so at the award where the pone reaches `need_p` the dealer's total is
unchanged by it, and `ladder[need_p] >= need_d` means the dealer got there strictly earlier.

**One ladder is enough for both seats**, which is the part worth noticing. A symmetric
`dealer -> pone` ladder would answer the same question, so storing both would be storing it twice.

**Compiled once per hand, queried once per board.** That is the point of the shape: the induction
evaluates one sampled hand against many boards (§5.7), and re-walking the sequence per board is what
makes the order expensive. Compiling is linear in the sequence; each board after that is a subtract
and a compare.

§6.4 leaves two things to settle that version_4 settled by accident, and both are settled here rather
than by a horizon and a sentinel. **How far the ordering reaches**: exactly as far as the points
actually scored, because the ladder is built per hand and indexed by points rather than by ply --
there is no horizon to exceed and so no "never" to represent. **Where it is stored**: beside the
totals in one object, since it is meaningless without them.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from version_5.src.jit.hand import DEALER, NOBODY, PONE
from version_5.src.jit.play import POINTS, SEAT

#: the largest single award the play can produce, by reason (§3.2)
_PER_LAY = 2 + 12 + 7 + 2       # fifteen, four of a kind, the longest run inside the limit, limit


@njit(cache=True)
def compile_leaf(seq, n, ladder):
    """
    Compile an ordered award sequence into `(points_pone, points_dealer)` plus the ladder.

    `ladder` is written for indices `1 .. points_pone`; entry 0 is set to zero so that a board
    needing nothing is answered without a special case. The caller owns the array and it must have
    room for `reach(size) + 1`.

    Linear in the sequence, and run **once** per hand.
    """
    pone = 0
    dealer = 0
    ladder[0] = 0
    for i in range(n):
        points = seq[i, POINTS]
        if seq[i, SEAT] == PONE:
            # the pone's total moves from `pone` to `pone + points`; every value it passes through
            # was first reached at this award, with the dealer holding what it holds now
            for a in range(pone + 1, pone + points + 1):
                ladder[a] = dealer
            pone += points
        else:
            dealer += points
    return pone, dealer


@njit(cache=True, inline='always')
def crossed_first(points_pone, points_dealer, ladder, need_pone, need_dealer):
    """
    Which seat crosses first from a board needing `need_pone` and `need_dealer`, or `NOBODY`.

    `need_*` is how many points that seat still needs to reach the target -- at least 1 on a live
    board (§3.4), since a board where either has already crossed is not a board.

    The comparison is the whole of §5.6: the pone is first exactly when the dealer had not yet got
    there at the moment the pone did.
    """
    can_pone = need_pone <= points_pone
    can_dealer = need_dealer <= points_dealer
    if not can_pone and not can_dealer:
        return NOBODY
    if not can_dealer:
        return PONE
    if not can_pone:
        return DEALER
    return PONE if ladder[need_pone] < need_dealer else DEALER


#: **The leaf does not report the final score of a decided hand, deliberately.**
#:
#: A crossing award can overshoot -- a seat needing three and awarded five finishes two past the
#: target -- and the ladder cannot recover by how much. It records the opponent's total at each of
#: this seat's thresholds, and two different overshoots leave identical ladders whenever the
#: opponent scored nothing between the two awards.
#:
#: Carrying it would mean a second array of the same length, and §6.4 is explicit that the leaves are
#: the large object. It buys nothing: §5.6's induction reads `W(S') = 1` when the hero has crossed
#: and `0` when the villain has, so the margin is not part of the value. When *nobody* crosses there
#: is no truncation at all and the successor board is `(points_pone, points_dealer)` exactly, which
#: is what `compile_leaf` already returns.
#:
#: A caller that genuinely needs the final score of a decided hand -- a log, a replay, a ladder
#: result -- has the sequence and should walk it with `jit.hand.walk`, which is what the driver does.
REPORTS_MARGIN = False


def reach(size) -> int:
    """
    How long a ladder can need to be: the most points one seat can take in a hand.

    **Structural rather than sampled** (§4.8, §7.7). version_4 quoted a smallest *observed* hand as
    though it were a bound, and §7.7 records that as a warrant failure rather than a rounding error.
    What is used here is the rules' own limits, summed:

      * his heels, two, to the dealer (§5.3's event 2);
      * the play, at most `_PER_LAY` per lay over `2 * kept` lays -- a fifteen, four of a kind, the
        longest run that fits inside the limit, and the limit itself;
      * the seat's own show, and the crib, each at most what `shown` cards can count.

    Deliberately loose. It sizes a buffer, and an undersized buffer is a silent overwrite (§3.7)
    while an oversized one costs a few hundred bytes once. A tight bound would be a nice thing to
    know and a bad thing to depend on.
    """
    per_show = 29 if size.ranks >= 13 else 4 * size.shown
    return 2 + _PER_LAY * 2 * size.kept + 2 * per_show


def ladder_for(size) -> np.ndarray:
    """A ladder array with room for any hand at this size."""
    return np.zeros(reach(size) + 1, dtype=np.int64)


@njit(cache=True)
def over_crib(pone, dealer, weight, ladder, values, board_pone, board_dealer, target,
              mine, theirs, heels, room, out):
    """
    One boundary's win probability at every crib score, compiled. `out` is `float64[width]`.

    §5.3's order, assembled per outcome: **heels** lifts every ladder entry the play wrote rather
    than a total, the **pone's show** (`mine`) extends the ladder, the **dealer's** (`theirs`) and
    the **crib** move only a total. Then `crossed_first` decides, and where nobody crossed the
    successor is read from the lattice's dealer plane -- the pone of this hand is the dealer of the
    next (§5.6).

    **The crib sweep sits inside the outcome loop**, which is the whole point: it is last in §5.3's
    order and shifts one total, so every crib score reuses the same `room`. A caller asking `at` once
    per score walks the outcomes `width` times over.

    **Why this is compiled and `crossed_first`'s caller was not.** The branch this loop takes depends
    on whether both seats could cross, and in Python that cost tracked the crossing fraction --
    measured from 333 us an object where nothing crosses to 22,202 us where everything does. Near the
    target, which is where §8's sweep *starts*, Python is at its worst. Compiled it is flat at 27-37
    us, so §5.6's hard case stops being the expensive one.
    """
    need_pone = target - board_pone
    need_dealer = target - board_dealer
    width = out.shape[0]
    for c in range(width):
        out[c] = 0.0

    for i in range(pone.shape[0]):
        got = pone[i]
        base = dealer[i] + heels
        # entry 0 is the dealer's total before anything scored, so heels does not lift it
        room[0] = ladder[i, 0]
        for a in range(1, got + 1):
            room[a] = ladder[i, a] + heels
        for a in range(got + 1, got + mine + 1):
            room[a] = base
        top = got + mine
        for c in range(width):
            below = base + theirs + c
            first = crossed_first(top, below, room, need_pone, need_dealer)
            if first == PONE:
                out[c] += weight[i]
            elif first != DEALER:
                out[c] += weight[i] * values[board_pone + top, board_dealer + below]
    return out


@njit(cache=True)
def over_starters(pone, dealer, weight, ladder, values, board_pone, board_dealer, target,
                  spread, mine, theirs, heels, crib, room):
    """
    §5.3's events 2, 4, 5 and 6 over **every starter rank**, in one call. Returns the pone's `W`.

    `spread[s]` is `P(starter rank s)`, `mine[s]` and `theirs[s]` the two shows at that starter,
    `heels[s]` the dealer's two where the cut is a jack, and `crib[s]` the crib's distribution
    there -- a row per starter because the crib's size depends on the cut, and collapsing that is
    §10.1's entry measured at 0.106 on a position where the crib decides the game.

    **The starter loop is inside because the dispatch was the cost.** `over_crib` compiled the
    contraction and left a Python loop calling it once a starter, which took a leaf cell from 42 us
    to 32 -- a 1.3x on a kernel worth 5,400x, because what remained was numba entry overhead times
    the rank count. A head at the standard size values 306,954,193 leaf cells with thirteen starter
    ranks each, so this loop is the difference between hours a board and minutes.
    """
    need_pone = target - board_pone
    need_dealer = target - board_dealer
    ranks = spread.shape[0]
    width = crib.shape[1]
    out = 0.0

    for s in range(ranks):
        share = spread[s]
        if share <= 0.0:
            continue
        lift = heels[s]
        show = mine[s]
        other = theirs[s]
        here = 0.0
        for i in range(pone.shape[0]):
            got = pone[i]
            base = dealer[i] + lift
            room[0] = ladder[i, 0]
            for a in range(1, got + 1):
                room[a] = ladder[i, a] + lift
            for a in range(got + 1, got + show + 1):
                room[a] = base
            top = got + show
            for c in range(width):
                part = crib[s, c]
                if part <= 0.0:
                    continue
                below = base + other + c
                first = crossed_first(top, below, room, need_pone, need_dealer)
                if first == PONE:
                    here += weight[i] * part
                elif first != DEALER:
                    here += weight[i] * part * values[board_pone + top, board_dealer + below]
        out += share * here
    return out


@njit(cache=True)
def fold_rows(cell_pone, cell_dealer, cell_weight, cell_ladder, owner, share, extend, shift,
              heels, out_pone, out_dealer, out_ladder, out_weight):
    """
    Every `(opponent, outcome)` as a row with §5.3's order applied. Returns how many were written.

    The **emit** half of a marginalisation. Merging identical rows is left to the caller and done
    with a lexsort, because the merge wants a dictionary and a kernel has none -- splitting the two
    is what lets the part that is a loop over cards be compiled at all.

    `owner[k]` says which opponent keep row `k` came from, so `share`, `extend` and `shift` are
    indexed per opponent rather than per row. `extend` lengthens the ladder (the pone's show, §5.3's
    event 4) and `shift` moves a total (the dealer's, event 5); which is which depends on the hero's
    seat, and the caller owns that choice.
    """
    width = out_ladder.shape[1]
    n = 0
    for k in range(cell_pone.shape[0]):
        at = owner[k]
        weight = share[at]
        if weight <= 0.0:
            continue
        top = cell_pone[k]
        base = cell_dealer[k] + heels
        total = top + extend[at]
        out_pone[n] = total
        out_dealer[n] = base + shift[at]
        out_ladder[n, 0] = cell_ladder[k, 0]
        for a in range(1, top + 1):
            out_ladder[n, a] = cell_ladder[k, a] + heels
        for a in range(top + 1, total + 1):
            out_ladder[n, a] = base
        for a in range(total + 1, width):
            out_ladder[n, a] = 0
        out_weight[n] = weight * cell_weight[k]
        n += 1
    return n


@njit(cache=True)
def over_block(start, count, pone, dealer, weight, ladder, spread, shows_pone, shows_dealer,
               heels, playable, idle, values, board_pone, board_dealer, target, room, out):
    """
    §5.3's events 2, 4 and 5 over **a whole leaf block**, in one call. `out` is `[rows, cols]`.

    `over_starters` does one cell across every starter; this does every cell of a leaf, which is the
    loop `head.Head._value_leaves` used to run in Python at one call a cell -- 306,954,193 of them
    at the standard size (§6.8).

    The block's outcomes are **packed ragged**: cell `(p, d)` owns rows `start[p, d]` through
    `start[p, d] + count[p, d]` of `pone`, `dealer`, `weight` and `ladder`, which is what lets one
    array carry cells whose outcome counts differ. `ladder` is padded to the block's widest.

    What is per cell is the starter distribution, because it reads both keeps. What is **not** is
    either show: `shows_pone[p]` depends only on what the pone kept and `shows_dealer[d]` only on
    what the dealer kept, so they are read per row and per column rather than rebuilt per cell.

    `playable` is false where the pair cannot be dealt at all, and those cells take `idle` -- the
    hand did not happen, so the board did not move (§6.3's clamp, one level up).
    """
    rows, cols = out.shape
    ranks = spread.shape[2]
    need_pone = target - board_pone
    need_dealer = target - board_dealer

    for p in range(rows):
        for d in range(cols):
            if not playable[p, d]:
                out[p, d] = idle
                continue
            first = start[p, d]
            stop = first + count[p, d]
            total = 0.0
            for s in range(ranks):
                share = spread[p, d, s]
                if share <= 0.0:
                    continue
                lift = heels[s]
                show = shows_pone[p, s]
                other = shows_dealer[d, s]
                here = 0.0
                for i in range(first, stop):
                    got = pone[i]
                    base = dealer[i] + lift
                    # entry 0 is the dealer's total before anything scored, so heels does not lift it
                    room[0] = ladder[i, 0]
                    for a in range(1, got + 1):
                        room[a] = ladder[i, a] + lift
                    for a in range(got + 1, got + show + 1):
                        room[a] = base
                    top = got + show
                    below = base + other
                    who = crossed_first(top, below, room, need_pone, need_dealer)
                    if who == PONE:
                        here += weight[i]
                    elif who != DEALER:
                        here += weight[i] * values[board_pone + top, board_dealer + below]
                total += share * here
            out[p, d] = total
    return out


@njit(cache=True)
def widen(flat, start, pone, out):
    """
    Ragged ladders back into the rectangle a block wants. `out` is `[outcomes, width]`, zeroed.

    A stored outcome keeps `pone[i] + 1` entries, which is all of its ladder that is ever read --
    `crossed_first` indexes it by a score the pone reached. A block wants one width for every
    outcome in it, so the store's ragged form has to be re-widened on the way in, and doing that a
    row at a time in Python is a loop over every outcome in the sweep.
    """
    for i in range(pone.shape[0]):
        base = start[i]
        for a in range(pone[i] + 1):
            out[i, a] = flat[base + a]
    return out


@njit(cache=True)
def resolve_rows(cell_pone, cell_dealer, cell_weight, cell_ladder, owner, share, extend, shift,
                 heels, need_pone, need_dealer, out_top, out_below, out_first, out_weight):
    """
    `fold_rows`, reduced to what a board can still tell one outcome from another by.

    **The ladder is read once, at one index.** `crossed_first` consults it only when both seats
    could cross, and then only at `need_pone`, comparing against `need_dealer` -- both fixed by the
    board. So an outcome's whole order carries exactly one bit here: whether the pone got there
    first. Two outcomes agreeing on `(top, below, first)` are indistinguishable at this board however
    their ladders differ, and `compress` was holding them apart.

    That is the collapse: a fold's merge keys go from 591 to **1** at the corner where every outcome
    decides, and still fall about 3x where none does, because an undecided outcome's value is
    `W(top, below)` and its ladder is dead information (§6.8).

    Writes no ladder at all, which also removes the `rows x width` array `fold_rows` needs.
    """
    n = 0
    for k in range(cell_pone.shape[0]):
        at = owner[k]
        weight = share[at]
        if weight <= 0.0:
            continue
        got = cell_pone[k]
        base = cell_dealer[k] + heels
        total = got + extend[at]

        first = 0
        if need_pone <= total:
            # the same three cases `fold_rows` writes, evaluated at one entry instead of all of them
            if need_pone == 0:
                lad = cell_ladder[k, 0]
            elif need_pone <= got:
                lad = cell_ladder[k, need_pone] + heels
            else:
                lad = base
            first = 1 if lad < need_dealer else 0

        out_top[n] = total
        out_below[n] = base + shift[at]
        out_first[n] = first
        out_weight[n] = weight * cell_weight[k]
        n += 1
    return n


@njit(cache=True)
def over_collapsed(top, below, first, weight, values, board_pone, board_dealer, target, offset,
                   out):
    """
    `[crib score]` -- the pone's win probability, from rows `resolve_rows` has already collapsed.

    `offset` shifts the dealer's total for every row, which is how a dealer-hero's suit half enters:
    being last in §5.3's order it moves one total and can reorder nothing, exactly like the crib.
    """
    need_pone = target - board_pone
    need_dealer = target - board_dealer
    width = out.shape[0]
    for c in range(width):
        out[c] = 0.0

    for i in range(top.shape[0]):
        this = top[i]
        can_pone = need_pone <= this
        for c in range(width):
            below_c = below[i] + offset + c
            can_dealer = need_dealer <= below_c
            if can_pone and can_dealer:
                got = 1.0 if first[i] == 1 else 0.0
            elif can_pone:
                got = 1.0
            elif can_dealer:
                got = 0.0
            else:
                got = values[board_pone + this, board_dealer + below_c]
            out[c] += weight[i] * got
    return out


@njit(cache=True)
def merge_lines(pone, dealer, ladder, weight, width, out_pone, out_dealer, out_ladder,
                out_weight):
    """
    Tie lines identical in totals **and** order, summed. Returns how many survived.

    What `boundary.compress` does, compiled. Two outcomes merge only when their ladders agree as
    well as their totals, because §5.6's whole point is that two hands with equal totals and
    different orders are not the same outcome.

    **A pairwise scan and not a dictionary**, which is right only because the lines are few: a cell
    carries 1.58 of them on average with a real continuation. The interpreted version built a dict,
    hashed `ladder[i].tobytes()` per line and rebuilt the arrays, and that overhead is most of a
    cell when there is usually nothing to merge at all.
    """
    n = 0
    for i in range(pone.shape[0]):
        at = -1
        for j in range(n):
            if out_pone[j] != pone[i] or out_dealer[j] != dealer[i]:
                continue
            same = True
            for a in range(width):
                if out_ladder[j, a] != ladder[i, a]:
                    same = False
                    break
            if same:
                at = j
                break
        if at >= 0:
            out_weight[at] += weight[i]
            continue
        out_pone[n] = pone[i]
        out_dealer[n] = dealer[i]
        for a in range(width):
            out_ladder[n, a] = ladder[i, a]
        out_weight[n] = weight[i]
        n += 1
    return n


@njit(cache=True)
def collapse_rows(cell_pone, cell_dealer, cell_weight, cell_ladder, owner, share, extend, shift,
                  heels, need_pone, need_dealer, span, acc, seen, touched,
                  out_top, out_below, out_first, out_weight):
    """
    `resolve_rows` and its merge, fused. Returns how many distinct keys came back.

    **The merge is a scatter, not a sort.** `(top, below, first)` are small bounded integers, so a
    row's key is an index and summing is `acc[key] += weight`. Sorting them instead -- which is what
    `np.unique(keyed, axis=0)` does, viewing each row as a void and byte-comparing -- took 131.85 ms
    against this loop's 1.25, to collapse 274,986 rows into 322 keys (§6.8). The rows themselves
    never need to exist: they are produced and consumed in one pass.

    `acc` and `seen` are scratch of `span * span * 2` and are **returned zeroed**, cleared through
    `touched` rather than wholesale, so the cost is the keys found and not the space they could have
    landed in. A caller reuses one buffer across every fold of a hero keep.
    """
    n = 0
    for k in range(cell_pone.shape[0]):
        at = owner[k]
        weight = share[at]
        if weight <= 0.0:
            continue
        got = cell_pone[k]
        base = cell_dealer[k] + heels
        total = got + extend[at]

        first = 0
        if need_pone <= total:
            # the ladder decides only when both seats could cross, and only at this one entry
            if need_pone == 0:
                lad = cell_ladder[k, 0]
            elif need_pone <= got:
                lad = cell_ladder[k, need_pone] + heels
            else:
                lad = base
            first = 1 if lad < need_dealer else 0

        below = base + shift[at]
        key = (total * span + below) * 2 + first
        # `seen` and not `acc == 0`, because a row may legitimately carry no weight and would
        # otherwise be counted again by the next row that lands on its key
        if seen[key] == 0:
            seen[key] = 1
            touched[n] = key
            n += 1
        acc[key] += weight * cell_weight[k]

    for i in range(n):
        key = touched[i]
        out_weight[i] = acc[key]
        acc[key] = 0.0
        seen[key] = 0
        out_first[i] = key % 2
        rest = key // 2
        out_below[i] = rest % span
        out_top[i] = rest // span
    return n

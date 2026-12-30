"""
The CFR passes, compiled (DESIGN.md §4.1c, §8's M9).

`model/solver.py` states what the passes do, in numpy over one node at a time; this is the same
walk with the interpreter taken out. §4.1c measures why: 9.2 s an iteration at the standard size
against about 0.3 s of actual arithmetic, the difference being 9.7 us a node of Python.

**Nothing here knows what a card is.** It walks flat arrays -- an order, per-node offsets, edges,
and where a holding lands when it crosses one -- which `model/solver.Flat` builds. That is what
keeps it in `jit/`, and what lets the two implementations be held to the same numbers rather than
to each other's structure.

**The go is a forced transition, not an action.** A seat holding no legal card does not choose to
pass, so no regret is kept for it: its reach crosses `pass_to` or `reset_to` according to whether
the opponent can answer, which it cannot see. The two branches are disjoint in the opponent's
reach, so coming back they add -- and must be masked exactly as going down, which the numpy
version got wrong first and `MINI` could not have caught, having no go at all.
"""
import numpy as np
from numba import njit, prange

#: what a `goflag` entry means on the acting seat's rows. The opponent's rows carry whether it can
#: answer instead, and `_across` is told which of the two it is testing
STRANDED = True

#: regret below this counts as none at all. **Not a tolerance, a floor.** Regret matching divides
#: by the total positive regret, so a row summing to 1e-18 of rounding noise produces a confident
#: pure strategy out of nothing -- and two implementations that round differently in the last bit
#: then disagree completely. Below the floor a row falls through to its uniform spread, which is
#: what the theory says any of these rows may play.
TINY = 1e-12


@njit(cache=True, parallel=True)
def match(order, leafy, turn, wid, acts_n, reg_at, steps, regret, sigma):
    """
    Regret matching into `sigma`, a row per `(node, acting class)`.

    A class with nothing positive yet spreads over its legal actions; a class with no legal action
    at all gets zeros, because it is stuck rather than choosing.

    **Across threads**: a node reads its own regrets and writes its own rows of `sigma`, so the
    nodes are independent and the answer is bit for bit the serial one.
    """
    for k in prange(order.shape[0]):
        index = order[k]
        cols = acts_n[index]
        if leafy[index] or cols == 0:
            continue
        rows = wid[index, turn[index]]
        base = reg_at[index]
        for c in range(rows):
            at = base + c * cols
            total = 0.0
            for s in range(cols):
                got = regret[at + s]
                if steps[at + s] >= 0 and got > 0.0:
                    sigma[at + s] = got
                    total += got
                else:
                    sigma[at + s] = 0.0
            if total > TINY:
                for s in range(cols):
                    sigma[at + s] /= total
            else:
                live = 0
                for s in range(cols):
                    if steps[at + s] >= 0:
                        live += 1
                if live > 0:
                    share = 1.0 / live
                    for s in range(cols):
                        sigma[at + s] = share if steps[at + s] >= 0 else 0.0


@njit(cache=True, inline='always')
def _across(seat, here, width, there, carry, carry_at, carry_n, carry_row, carry_to,
            flags, mask_at, want, source, sink, pull):
    """
    Carry one seat's vector across an edge it crosses without laying.

    `pull` false sends `source` down into `sink`; true brings `sink`'s values back into `source`.
    `mask_at` of -1 takes every row, and otherwise only those whose flag matches `want` -- which is
    how the stranded holdings and the two halves of the opponent's split are selected, going down
    and coming back by the same test.
    """
    if carry < 0:
        for c in range(width):
            if mask_at >= 0 and flags[mask_at + c] != want:
                continue
            if pull:
                source[c] += sink[seat, there + c]
            else:
                sink[seat, there + c] += source[c]
    else:
        start = carry_at[carry]
        for j in range(carry_n[carry]):
            c = carry_row[start + j]
            if mask_at >= 0 and flags[mask_at + c] != want:
                continue
            if pull:
                source[c] += sink[seat, there + carry_to[start + j]]
            else:
                sink[seat, there + carry_to[start + j]] += source[c]


@njit(cache=True)
def forward(order, leafy, turn, off, wid, acts_n, reg_at, steps, sigma,
            kid_at, kid_n, kid_to, kid_slot, kid_carry,
            pass_to, reset_to, pass_carry, reset_carry, goflag,
            carry_at, carry_n, carry_row, carry_to,
            reach, prior_pone, prior_dealer, root, buf_m, buf_t):
    """Reach, root to leaves. The opponent's reach is the belief everything downstream reads."""
    for i in range(reach.shape[1]):
        reach[0, i] = 0.0
        reach[1, i] = 0.0
    for c in range(wid[root, 0]):
        reach[0, off[root, 0] + c] = prior_pone[c]
    for c in range(wid[root, 1]):
        reach[1, off[root, 1] + c] = prior_dealer[c]

    for k in range(order.shape[0]):
        index = order[k]
        if leafy[index]:
            continue
        mine = turn[index]
        theirs = 1 - mine
        here_m, here_t = off[index, mine], off[index, theirs]
        wide_m, wide_t = wid[index, mine], wid[index, theirs]
        cols = acts_n[index]
        base = reg_at[index]

        for c in range(wide_t):
            buf_t[c] = reach[theirs, here_t + c]

        for e in range(kid_at[index], kid_at[index] + kid_n[index]):
            child = kid_to[e]
            slot = kid_slot[e]
            live = False
            for c in range(wide_m):
                if steps[base + c * cols + slot] >= 0:
                    live = True
                    break
            if not live:
                continue
            below = off[child, mine]
            for c in range(wide_m):
                goes = steps[base + c * cols + slot]
                if goes >= 0:
                    reach[mine, below + goes] += (reach[mine, here_m + c]
                                                  * sigma[base + c * cols + slot])
            _across(theirs, here_t, wide_t, off[child, theirs], kid_carry[e],
                    carry_at, carry_n, carry_row, carry_to, goflag, -1, True,
                    buf_t, reach, False)

        if pass_to[index] < 0 and reset_to[index] < 0:
            continue
        #: **no stranded holding means no go**, and then the edge is unreachable for *both* seats.
        #: Masking the mover alone is not enough: the opponent's reach would still flow down a
        #: line that cannot happen, which is a doubling wherever two parents share a reset.
        stranded = False
        for c in range(wide_m):
            if goflag[here_m + c] == STRANDED:
                stranded = True
                break
        if not stranded:
            continue
        for c in range(wide_m):
            buf_m[c] = reach[mine, here_m + c]
        for which in range(2):
            edge = pass_to[index] if which == 0 else reset_to[index]
            if edge < 0:
                continue
            cm = pass_carry[index, mine] if which == 0 else reset_carry[index, mine]
            ct = pass_carry[index, theirs] if which == 0 else reset_carry[index, theirs]
            _across(mine, here_m, wide_m, off[edge, mine], cm,
                    carry_at, carry_n, carry_row, carry_to, goflag, here_m, STRANDED,
                    buf_m, reach, False)
            #: the opponent splits -- answering takes the pass, not answering takes the reset
            _across(theirs, here_t, wide_t, off[edge, theirs], ct,
                    carry_at, carry_n, carry_row, carry_to, goflag, here_t, which == 0,
                    buf_t, reach, False)


@njit(cache=True, parallel=True)
def leaf_values(order, leafy, off, wid, leaf_at, leafv, reach, value):
    """
    Every leaf's value to both seats, **across threads**: a leaf reads only the reach and its own
    matrix and writes only its own rows of `value`, so the leaves are independent of each other and
    of the walk that follows, which reads them. Most of `backward` at `STANDARD` is this.

    **One row-major pass for both seats.** The dealer's sums used to walk each matrix by column, a
    stride of `wide_d`; here each still adds its terms in the same order -- pone rows ascending,
    from zero -- so the values are bit for bit what they were.
    """
    for k in prange(order.shape[0]):
        index = order[k]
        if not leafy[index]:
            continue
        pone, dealer = off[index, 0], off[index, 1]
        wide_p, wide_d = wid[index, 0], wid[index, 1]
        base = leaf_at[index]
        for d in range(wide_d):
            value[1, dealer + d] = 0.0
        for p in range(wide_p):
            total = 0.0
            row = base + p * wide_d
            mass = reach[0, pone + p]
            for d in range(wide_d):
                got = leafv[row + d]
                total += reach[1, dealer + d] * got
                value[1, dealer + d] += mass * got
            value[0, pone + p] = total


@njit(cache=True)
def backward(order, leafy, turn, off, wid, acts_n, reg_at, steps, sigma,
             kid_at, kid_n, kid_to, kid_slot, kid_carry,
             pass_to, reset_to, pass_carry, reset_carry, goflag,
             carry_at, carry_n, carry_row, carry_to,
             leaf_at, leafv, reach, value, regret, sums, buf_m, buf_t, each, learn):
    """
    Values, leaves to root, with regrets taken where a seat chose.

    A seat that did not act keeps its holdings, so its value is the plain sum over the edges -- the
    acting seat's probabilities are already inside each child's own reach. The actor weights its
    children by its strategy and follows its holdings down.

    `learn` false leaves the regrets and the strategy sums alone, which is what a measurement of
    the strategy the solve already has needs: reading it must not change it.
    """
    for i in range(value.shape[1]):
        value[0, i] = 0.0
        value[1, i] = 0.0
    leaf_values(order, leafy, off, wid, leaf_at, leafv, reach, value)

    for k in range(order.shape[0] - 1, -1, -1):
        index = order[k]
        if leafy[index]:
            continue

        mine = turn[index]
        theirs = 1 - mine
        here_m, here_t = off[index, mine], off[index, theirs]
        wide_m, wide_t = wid[index, mine], wid[index, theirs]
        cols = acts_n[index]
        base = reg_at[index]
        for c in range(wide_m):
            buf_m[c] = 0.0
        for c in range(wide_t):
            buf_t[c] = 0.0

        if cols > 0:
            for c in range(wide_m * cols):
                each[c] = 0.0
            for e in range(kid_at[index], kid_at[index] + kid_n[index]):
                child = kid_to[e]
                slot = kid_slot[e]
                live = False
                for c in range(wide_m):
                    if steps[base + c * cols + slot] >= 0:
                        live = True
                        break
                if not live:
                    continue
                below = off[child, mine]
                for c in range(wide_m):
                    goes = steps[base + c * cols + slot]
                    if goes >= 0:
                        each[c * cols + slot] = value[mine, below + goes]
                _across(theirs, here_t, wide_t, off[child, theirs], kid_carry[e],
                        carry_at, carry_n, carry_row, carry_to, goflag, -1, True,
                        buf_t, value, True)
            for c in range(wide_m):
                total = 0.0
                for s in range(cols):
                    total += each[c * cols + s] * sigma[base + c * cols + s]
                buf_m[c] = total
            #: **sign is the only place the seats differ.** Values are the pone's differential, so
            #: the dealer's regret is on its negation and both then maximise their own
            if learn:
                flip = 1.0 if mine == 0 else -1.0
                for c in range(wide_m):
                    here = reach[mine, here_m + c]
                    for s in range(cols):
                        at = base + c * cols + s
                        if steps[at] >= 0:
                            regret[at] += flip * (each[c * cols + s] - buf_m[c])
                        sums[at] += here * sigma[at]

        stranded = False
        if pass_to[index] >= 0 or reset_to[index] >= 0:
            for c in range(wide_m):
                if goflag[here_m + c] == STRANDED:
                    stranded = True
                    break
        if stranded:
            for which in range(2):
                edge = pass_to[index] if which == 0 else reset_to[index]
                if edge < 0:
                    continue
                cm = pass_carry[index, mine] if which == 0 else reset_carry[index, mine]
                ct = pass_carry[index, theirs] if which == 0 else reset_carry[index, theirs]
                _across(mine, here_m, wide_m, off[edge, mine], cm,
                        carry_at, carry_n, carry_row, carry_to, goflag, here_m, STRANDED,
                        buf_m, value, True)
                _across(theirs, here_t, wide_t, off[edge, theirs], ct,
                        carry_at, carry_n, carry_row, carry_to, goflag, here_t, which == 0,
                        buf_t, value, True)

        for c in range(wide_m):
            value[mine, here_m + c] = buf_m[c]
        for c in range(wide_t):
            value[theirs, here_t + c] = buf_t[c]


@njit(cache=True)
def best_response(responder, order, leafy, turn, off, wid, acts_n, reg_at, steps,
                  kid_at, kid_n, kid_to, kid_slot, kid_carry,
                  pass_to, reset_to, pass_carry, reset_carry, goflag,
                  carry_at, carry_n, carry_row, carry_to,
                  leaf_at, leafv, reach, value, buf_m):
    """
    The best a seat can do against the reach already in `reach`, as a counterfactual value vector.

    **Only the responder's vector is carried.** Where the responder acts it takes the best action
    rather than the strategy's average of them; where the opponent acts it sums, because the
    opponent's own probabilities are already inside the reach this was handed. That reach is what
    freezes the opponent -- §4.1b -- and it is the opponent's *mixed* strategy rather than a
    purified one, which is the whole point of measuring against it.

    `value[responder]` is filled; the other row is left alone.
    """
    bigger = responder == 0
    for i in range(value.shape[1]):
        value[responder, i] = 0.0

    for k in range(order.shape[0] - 1, -1, -1):
        index = order[k]
        if leafy[index]:
            pone, dealer = off[index, 0], off[index, 1]
            wide_p, wide_d = wid[index, 0], wid[index, 1]
            base = leaf_at[index]
            if responder == 0:
                for p in range(wide_p):
                    total = 0.0
                    row = base + p * wide_d
                    for d in range(wide_d):
                        total += reach[1, dealer + d] * leafv[row + d]
                    value[0, pone + p] = total
            else:
                for d in range(wide_d):
                    total = 0.0
                    for p in range(wide_p):
                        total += reach[0, pone + p] * leafv[base + p * wide_d + d]
                    value[1, dealer + d] = total
            continue

        mine = turn[index]
        here = off[index, responder]
        wide = wid[index, responder]
        cols = acts_n[index]
        base = reg_at[index]
        for c in range(wide):
            buf_m[c] = 0.0

        if cols > 0 and mine == responder:
            found = np.zeros(wide, dtype=np.bool_)
            for e in range(kid_at[index], kid_at[index] + kid_n[index]):
                child = kid_to[e]
                slot = kid_slot[e]
                below = off[child, responder]
                for c in range(wide):
                    goes = steps[base + c * cols + slot]
                    if goes < 0:
                        continue
                    got = value[responder, below + goes]
                    if not found[c] or (got > buf_m[c] if bigger else got < buf_m[c]):
                        buf_m[c] = got
                        found[c] = True
        elif cols > 0:
            for e in range(kid_at[index], kid_at[index] + kid_n[index]):
                child = kid_to[e]
                slot = kid_slot[e]
                live = False
                for c in range(wid[index, mine]):
                    if steps[base + c * cols + slot] >= 0:
                        live = True
                        break
                if not live:
                    continue
                _across(responder, here, wide, off[child, responder], kid_carry[e],
                        carry_at, carry_n, carry_row, carry_to, goflag, -1, True,
                        buf_m, value, True)

        stranded = False
        if pass_to[index] >= 0 or reset_to[index] >= 0:
            for c in range(wid[index, mine]):
                if goflag[off[index, mine] + c] == STRANDED:
                    stranded = True
                    break
        if stranded:
            mask_at = here if mine == responder else here
            for which in range(2):
                edge = pass_to[index] if which == 0 else reset_to[index]
                if edge < 0:
                    continue
                carry = (pass_carry[index, responder] if which == 0
                         else reset_carry[index, responder])
                want = STRANDED if mine == responder else (which == 0)
                _across(responder, here, wide, off[edge, responder], carry,
                        carry_at, carry_n, carry_row, carry_to, goflag, mask_at, want,
                        buf_m, value, True)

        for c in range(wide):
            value[responder, here + c] = buf_m[c]


@njit(cache=True)
def _edge_map(carry, width, carry_at, carry_n, carry_row, carry_to,
              flags, mask_at, want, out):
    """Where each of a seat's rows lands across an edge, or -1 where it does not survive."""
    for c in range(width):
        out[c] = -1
    if carry < 0:
        for c in range(width):
            if mask_at >= 0 and flags[mask_at + c] != want:
                continue
            out[c] = c
        return
    start = carry_at[carry]
    for j in range(carry_n[carry]):
        c = carry_row[start + j]
        if mask_at >= 0 and flags[mask_at + c] != want:
            continue
        out[c] = carry_to[start + j]


@njit(cache=True)
def pair_values(order, leafy, turn, off, wid, acts_n, reg_at, steps, sigma,
                kid_at, kid_n, kid_to, kid_slot, kid_carry,
                pass_to, reset_to, pass_carry, reset_carry, goflag,
                carry_at, carry_n, carry_row, carry_to,
                cell_at, cells, leaf_at, leafv, map_m, map_t):
    """
    What the play is worth for **each pair of holdings**, under a frozen strategy.

    `backward` contracts the opponent's axis against its reach, which is what makes a pass
    vector-valued and cheap. That contraction is exactly what a discard stage cannot use: it has
    to weight the opponent's holdings by a distribution that depends on the hero's own cards, so
    it needs `V[pone class][dealer class]` and not a value already averaged over one belief
    (§4.2, M11).

    **No reach appears here, and that makes the recursion simpler rather than harder.** In the
    vector form the actor's probabilities arrive inside the opponent's reach, so the opponent's
    value is a plain sum over edges and only the actor weights by `sigma`. Carrying the pair
    leaves nothing to hide them in, so one weighted sum over edges serves both axes:

        M[node][p][d] = sum over actions a of sigma(actor's class -> a) * M[child][p'][d']

    with a go edge contributing unweighted, because a go is not an action and nothing chose it.

    Every node gets a block, `cell_at` says where, and the root's block is the answer -- at the
    root a node's own classes **are** the root classes, which is what makes one pass enough.
    """
    for k in range(order.shape[0] - 1, -1, -1):
        index = order[k]
        at = cell_at[index]
        wide_p, wide_d = wid[index, 0], wid[index, 1]
        if leafy[index]:
            base = leaf_at[index]
            for i in range(wide_p * wide_d):
                cells[at + i] = leafv[base + i]
            continue
        for i in range(wide_p * wide_d):
            cells[at + i] = 0.0

        mine = turn[index]
        theirs = 1 - mine
        here_m, here_t = off[index, mine], off[index, theirs]
        wide_m, wide_t = wid[index, mine], wid[index, theirs]
        cols = acts_n[index]
        base = reg_at[index]

        for e in range(kid_at[index], kid_at[index] + kid_n[index]):
            child = kid_to[e]
            slot = kid_slot[e]
            _edge_map(kid_carry[e], wide_t, carry_at, carry_n, carry_row, carry_to,
                      goflag, -1, True, map_t)
            below = cell_at[child]
            under = wid[child, 1]
            for c in range(wide_m):
                goes = steps[base + c * cols + slot]
                if goes < 0:
                    continue
                prob = sigma[base + c * cols + slot]
                if prob == 0.0:
                    continue
                for t in range(wide_t):
                    o = map_t[t]
                    if o < 0:
                        continue
                    if mine == 0:
                        cells[at + c * wide_d + t] += prob * cells[below + goes * under + o]
                    else:
                        cells[at + t * wide_d + c] += prob * cells[below + o * under + goes]

        stranded = False
        if pass_to[index] >= 0 or reset_to[index] >= 0:
            for c in range(wide_m):
                if goflag[here_m + c] == STRANDED:
                    stranded = True
                    break
        if not stranded:
            continue

        for which in range(2):
            edge = pass_to[index] if which == 0 else reset_to[index]
            if edge < 0:
                continue
            cm = pass_carry[index, mine] if which == 0 else reset_carry[index, mine]
            ct = pass_carry[index, theirs] if which == 0 else reset_carry[index, theirs]
            _edge_map(cm, wide_m, carry_at, carry_n, carry_row, carry_to,
                      goflag, here_m, STRANDED, map_m)
            _edge_map(ct, wide_t, carry_at, carry_n, carry_row, carry_to,
                      goflag, here_t, which == 0, map_t)
            below = cell_at[edge]
            under = wid[edge, 1]
            for c in range(wide_m):
                goes = map_m[c]
                if goes < 0:
                    continue
                for t in range(wide_t):
                    o = map_t[t]
                    if o < 0:
                        continue
                    if mine == 0:
                        cells[at + c * wide_d + t] += cells[below + goes * under + o]
                    else:
                        cells[at + t * wide_d + c] += cells[below + o * under + goes]


@njit(cache=True)
def gather_spread(first, stop, rows_at, rows_n, rows_deal, cols_at, cols_n, cols_deal,
                  reach_at, base_at, reach, share0, share1, boards, cols,
                  deal_out, board_out, mass_out):
    """
    Every leaf cell as `(deal pair, the board the play left, how much mass reached it)`.

    §4.3j's gather. The two seats' reaches multiply because a CFR reach carries one seat's own
    choices and nothing of the other's, so their product is the chance the pair arrives here
    given the deal -- and the prior divides out because a spread is conditional on that deal.

    Emits a row per cell rather than accumulating, because the caller sorts: a deal reaches only
    a few dozen distinct boards, so reducing is cheap and a dense accumulator over every board a
    deal *could* reach would be most of a gigabyte to zero between chunks.
    """
    n = 0
    for leaf in range(first, stop):
        wide = cols_n[leaf]
        if wide == 0:
            continue
        for r in range(rows_n[leaf]):
            p = rows_deal[rows_at[leaf] + r]
            mine = reach[0, reach_at[leaf, 0] + r] / share0[p]
            if mine <= 0.0:
                continue
            base = base_at[leaf] + r * wide
            for c in range(wide):
                q = cols_deal[cols_at[leaf] + c]
                theirs = reach[1, reach_at[leaf, 1] + c] / share1[q]
                if theirs <= 0.0:
                    continue
                deal_out[n] = p * cols + q
                board_out[n] = np.int64(boards[base + c])
                mass_out[n] = mine * theirs
                n += 1
    return n


@njit(cache=True)
def observe(belief, reach, played):
    """
    `belief += (reach - belief) / played` in place, element by element in the same arithmetic --
    numpy's form built two arrays the size of the axis every pass to say this.
    """
    for seat in range(belief.shape[0]):
        for i in range(belief.shape[1]):
            belief[seat, i] += (reach[seat, i] - belief[seat, i]) / played

"""
Card removal inside the ply-5 kernel (DESIGN.md §4.6b): `jit/sweep.py`'s three resolve kernels,
copied, with the one-card belief multiplied per two-card class by the pair weight `K[p, d]`.

**A prototype beside `src`, not in it**: the copies differ from the originals only where `kw` and
`k0` appear, and `k0 < 0` is the original kernel exactly (`compat_leaf_check.py` holds them to that).
"""
import numpy as np
from numba import njit

from version_6.src.jit import awards as tariff  # noqa: F401 -- read by the copied kernels
from version_6.src.jit import play as kernel  # noqa: F401
import compat_prototype as compat


@njit(cache=True)
def resolve_21(pairs, alts, ranks1, ranks2, state0, rules, utility, report, slot0, slot1,
               w_one, out, scores, kw, k0):
    """
    A tabulated unit read against one objective and one belief. `out[mover class][opponent class]`.

    **Two tables: one the mover decides by, one this reports.** `utility` governs every argmax
    below and `report` is what lands in `out`; passing the same array for both is the ordinary
    solve. They separate because a caller may need a *different functional of the same play* --
    the probability of one outcome, say -- without disturbing the strategy that produced it. An
    indicator passed as `utility` would make the mover play to maximise that one outcome, which
    is a different game; passed as `report` it measures the game actually being played.

    That is §4.3a stated more exactly than the single-table form could: the objective governs the
    *choice*, and what is read off afterwards is free.

    **Three argmaxes, because the mover knows different things in each.** Where it can lay now it
    chooses on the belief, guessing at the one card the opponent holds. Where it is stuck and the
    opponent answers, that card is on the table before the mover picks an order, so the choice is
    per cell with nothing hidden. Where neither can act, the go opens a fresh series the mover
    leads still guessing, which is `alt`.

    This is the per-iteration half of §4.3b's split: no walk runs here, and the objective is
    applied to each outcome before the average the argmax reads, which is what §4.3a requires.

    `slot0` and `slot1` are rows of `resolved_lines`: the base the leaf carries, and the base
    after the go the public record already shows. Which row the go line reads is the caller's to
    say, because the caller is what built the rows.
    """
    mover = state0[kernel.TURN]
    bigger = mover == 0
    small = ranks1.shape[0]
    here = state0[kernel.TOTAL]
    last = state0[kernel.LAST]
    leader = 1 - last if last != tariff.NOBODY else mover
    alt = alts[mover]

    for p in range(ranks2.shape[0]):
        a = ranks2[p, 0]
        b = ranks2[p, 1]
        free = kernel.fits(here, a, rules) or kernel.fits(here, b, rules)

        #: both orders priced per opponent card, kept so the chosen one is not priced twice
        chosen, mark, flag = 0, 0.0, False
        for slot in range(2):
            first = a if slot == 0 else b
            second = b if slot == 0 else a
            if slot == 1 and a == b:
                for d in range(small):
                    scores[1, d] = scores[0, d]
                continue
            if free and not kernel.fits(here, first, rules):
                for d in range(small):
                    scores[slot, d] = 0.0
                continue
            total, mass = 0.0, 0.0
            for d in range(small):
                if free:
                    score = utility[slot0, pairs[first, second, d]]
                else:
                    score = utility[slot1, alt[first, second, d]]
                scores[slot, d] = score
                w = w_one[d] if k0 < 0 else w_one[d] * kw[k0 + p * small + d]
                total += w * score
                mass += w
            if mass > 0.0:
                total /= mass
            if not flag or (total > mark if bigger else total < mark):
                mark, chosen, flag = total, slot, True

        pick = a if chosen == 0 else b
        rest = b if chosen == 0 else a
        if free:
            #: the choice was made on `utility`; what is written is `report` of the same line
            for d in range(small):
                out[p, d] = report[slot0, pairs[pick, rest, d]]
            continue

        for d in range(small):
            if kernel.fits(here, ranks1[d, 0], rules) or leader != mover:
                best, show, seen = 0.0, 0.0, False
                for slot in range(2):
                    first = a if slot == 0 else b
                    second = b if slot == 0 else a
                    if slot == 1 and a == b:
                        continue
                    score = utility[slot0, pairs[first, second, d]]
                    if not seen or (score > best if bigger else score < best):
                        best, seen = score, True
                        show = report[slot0, pairs[first, second, d]]
                out[p, d] = show
            else:
                out[p, d] = report[slot1, alt[pick, rest, d]]


@njit(cache=True)
def resolve_12(base, shown, usealt, pairs, alts, ranks1, ranks2, swapped, rules,
               utility, report, slot0, slot1, w_one, out, work, scores, kw, k0):
    """
    A tabulated one-against-two leaf read against one belief.

    Everything the mover can answer came out of `tabulate_12` and is already utility. What is left
    is the pass, and a pass hands the choice to the opponent -- which is `resolve_21` with the
    seats swapped, so the two shapes share one tensor and one resolve.
    """
    resolve_21(pairs, alts, ranks1, ranks2, swapped, rules, utility, report,
               slot0, slot1, w_one, work, scores, kw, k0)
    for p in range(out.shape[0]):
        for d in range(out.shape[1]):
            out[p, d] = work[d, p] if usealt[p, d] else shown[p, d]


@njit(cache=True)
def resolve_sweep(first, stop, holds, unit, turn, told, series_all, state_all, slot_all,
                  rows_at, rows_n, rows_i, cols_at, cols_n, cols_i,
                  bel_at, bel_n, bel_i, bel_off, reach, base_at,
                  store21, swap21, base12, show12, flag12, store30, show30, alts,
                  ranks1, ranks2, rules, utility, report, leafv,
                  out21, out12, work, scores, w_one, series, state, kw, k_at):
    """
    Every leaf resolved and scattered into the flat leaf array, in one call.

    **The loop is the optimization, not the arithmetic inside it.** Measured leaf by leaf from
    Python the resolve costs 51 us, of which 3.6 us is this kernel and the rest is the interpreter
    building index arrays for the compaction -- the same gap §4.1c found in the CFR pass, for the
    same reason. Compiled, the scatter is a pair of nested loops over indices that are already
    arrays.

    Reads the belief straight out of the solve's `reach`, expanded into the ladder's class space
    and compacted again on the way out, because the kernels index every class and the solver
    indexes only what §4.4a leaves admissible.
    """
    small = w_one.shape[0]
    for leaf in range(first, stop):
        for i in range(series.shape[0]):
            series[i] = series_all[leaf, i]
        for i in range(state.shape[0]):
            state[i] = state_all[leaf, i]
        slot0 = slot_all[leaf, 0]
        slot1 = slot_all[leaf, 1]
        mine = holds[leaf]

        if mine != 3:
            for k in range(small):
                w_one[k] = 0.0
            seat = told[leaf]
            start = bel_at[leaf]
            for j in range(bel_n[leaf]):
                w_one[bel_i[start + j]] = reach[seat, bel_off[leaf] + j]

        if mine == 2:
            resolve_21(store21[unit[leaf]], alts, ranks1, ranks2, state, rules, utility,
                       report, slot0, slot1, w_one, out21, scores, kw, k_at[leaf])
        elif mine == 1:
            at = unit[leaf]
            state[kernel.TURN] = 1 - state[kernel.TURN]
            resolve_12(base12[at], show12[at], flag12[at], swap21[at], alts, ranks1, ranks2,
                       state, rules, utility, report, slot0, slot1, w_one, out12, work,
                       scores, kw, k_at[leaf])

        wide = cols_n[leaf]
        out = base_at[leaf]
        here = turn[leaf]
        for r in range(rows_n[leaf]):
            pr = rows_i[rows_at[leaf] + r]
            for c in range(wide):
                cc = cols_i[cols_at[leaf] + c]
                if mine == 3:
                    got = show30[unit[leaf], pr if here == 0 else cc, 0]
                elif mine == 2:
                    got = out21[pr, cc] if here == 0 else out21[cc, pr]
                else:
                    got = out12[pr, cc] if here == 0 else out12[cc, pr]
                leafv[out + r * wide + c] = got


def leaf_weights(tab, layout):
    """
    `(kw, k_at)`: per leaf with a one-card seat, `K[p, d]` over the full class spaces the kernel
    walks -- `p` the two-card holder's class, `d` the one-card holder's -- each completed by the
    ranks that seat has laid at the leaf. `k_at` is `-1` where nobody holds one card.
    """
    one, two = tab.room[0], tab.room[1]
    size = layout.size
    t = compat.ratio_table(size)
    leaves = [index for index, node in enumerate(layout.nodes) if node.leaf]
    k_at = np.full(len(leaves), -1, dtype=np.int64)
    chunks, running = [], 0
    for at, index in enumerate(leaves):
        told = int(tab.told[at])
        if told < 0:
            continue
        node = layout.nodes[index]
        P = np.zeros((two.shape[0], size.ranks), dtype=np.int64)
        for p in range(two.shape[0]):
            for r in tuple(two[p]) + tuple(node.laid[1 - told]):
                P[p, r] += 1
        D = np.zeros((one.shape[0], size.ranks), dtype=np.int64)
        for d in range(one.shape[0]):
            for r in tuple(one[d]) + tuple(node.laid[told]):
                D[d, r] += 1
        k = compat.pair_weight(P, D, t).ravel()
        k_at[at] = running
        chunks.append(k)
        running += k.size
    return np.concatenate(chunks), k_at


class Joint:
    """A tabulate whose leaves are solved and weighted as one deck deals them."""

    def __init__(self, inner, weight, kw, k_at):
        self.inner, self.weight, self.kw, self.k_at = inner, weight, kw, k_at

    def resolve(self, reach, leafv, report=None):
        s = self.inner
        one, two, rules, table, keyed = s.room
        resolve_sweep(
            0, s.count, s.holds, s.unit, s.turn, s.told, s.series, s.state, s.slots,
            s.rows_at, s.rows_n, s.rows_i, s.cols_at, s.cols_n, s.cols_i,
            s.bel_at, s.bel_n, s.bel_i, s.bel_off, reach, s.base_at,
            s.store21, s.swap21, s.base12, s.base12 if report is None else s.show12, s.flag12,
            s.store30, s.store30 if report is None else s.show30, s.alts,
            one, two, rules, keyed, keyed if report is None else report,
            leafv, *s.scratch, self.kw, self.k_at, np.zeros(0), 0.0)
        if self.weight is not None:
            leafv[:self.weight.size] *= self.weight

    def __getattr__(self, name):
        return getattr(self.inner, name)

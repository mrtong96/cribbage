"""
The compiled head pass (DESIGN.md §18.5 V4, §15).

`head.py` costs about four seconds a regret-matching pass, and a round of §18.5's loop is a hundred
of them. This is the same pass over flat arrays.

**It is worth about three times, and the reason it is not more is worth stating.** Measured against
`head.py`: the value pass 2.0x, the best response 1.9x, the regret-matching pass 2.4x, and 3.0x on
that pass at single precision. §18.5 predicted about eight, from the observation that the head runs
at roughly 88 million matrix cells a second against numpy's rough ceiling of a thousand million.
**That reasoning was wrong.** The 88 million averages over the whole tree, where thousands of tiny
nodes carry dispatch overhead; the large nodes were already running near bandwidth *inside numpy*,
and a scalar loop does not beat numpy's SIMD on a three-million-element array. Only the small nodes
had overhead to remove.

Where the tail kernel won 163 to 323 times, it was overhead-bound: two and a half cells of
arithmetic a node. The head is bandwidth-bound at **12,580 cells a node**, and the remaining win is
in bytes moved rather than calls avoided — which is why `float32` is worth as much again as
compiling was, halving what a tree holds for an error of about 1e-7.

**The tree is a DAG, and this pass treats it as one.** `head.descend` recurses, so a node reached by
two parents is visited twice and its regret is updated between the visits, leaving the second visit
reading a strategy the same iteration already moved. A node's value does not depend on how it was
reached, and the counterfactual weights simply add, so the correct pass computes every strategy
once, accumulates reach over parents, and updates every regret at the end. That is a fix rather than
a port: with a fixed strategy the two agree exactly, which is what `test_head_kernel.py` asserts,
and under regret matching this one is right where they differ.

**No scratch grows with the tree.** An earlier version of this idea kept each node's action values
in a buffer sized by summing over nodes, which reached gigabytes on the widest positions; the
backward pass consumes a node's action values before moving on, so they are recomputed from the
child rather than stored.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from version_4.src.pegging import head

PONE, DEALER = head.PONE, head.DEALER


def order_of(nodes, root) -> np.ndarray:
    """Topological order, parents first. Asserts the tree really is acyclic."""
    colour = np.zeros(len(nodes), np.int8)
    out: list[int] = []
    stack = [(root, False)]
    while stack:
        index, done = stack.pop()
        if done:
            colour[index] = 2
            out.append(index)
            continue
        if colour[index] == 2:
            continue
        assert colour[index] != 1, 'cycle in the head tree'
        colour[index] = 1
        stack.append((index, True))
        node = nodes[index]
        kids = list(node.kids)
        if node.pass_to >= 0:
            kids.append(node.pass_to)
        if node.reset_to >= 0:
            kids.append(node.reset_to)
        for kid in kids:
            if colour[kid] != 2:
                stack.append((kid, False))
    return np.array(out[::-1], dtype=np.int64)


class Flat:
    """
    The head tree as plain arrays.

    Nothing here is a Python object once a pass starts: every row is addressed by an offset, so the
    inner loops touch no refcounted container. That lesson came from `tail_table.py`, where reading
    a `typed.List` per node serialised threads on one cache line.
    """

    __slots__ = ('order', 'root', 'rows', 'cols', 'turn', 'held', 'leafy', 'award', 'pass_to',
                 'reset_to', 'voff', 'coff', 'aoff', 'roff', 'poff', 'value', 'chance', 'legal',
                 'regret', 'total', 'sigma', 'score', 'reach', 'rank', 'kid', 'pts', 'act_mask',
                 'leaf_at', 'hoff', 'hold')

    def __init__(self, nodes, root, blocks, dtype=np.float64):
        n = len(nodes)
        self.order = order_of(nodes, root)
        self.root = root
        self.rows = np.array([node.shape[0] for node in nodes], np.int64)
        self.cols = np.array([node.shape[1] for node in nodes], np.int64)
        self.turn = np.array([node.turn for node in nodes], np.int64)
        self.held = np.array([head.HELD - len(node.laid[node.turn]) for node in nodes], np.int64)
        self.leafy = np.array([node.leaf is not None for node in nodes], np.bool_)
        self.award = np.array([node.award for node in nodes], dtype)
        self.pass_to = np.array([node.pass_to for node in nodes], np.int64)
        self.reset_to = np.array([node.reset_to for node in nodes], np.int64)

        self.voff = np.zeros(n + 1, np.int64)
        self.coff = np.zeros(n + 1, np.int64)
        self.aoff = np.zeros(n + 1, np.int64)
        self.roff = np.zeros(n + 1, np.int64)
        self.poff = np.zeros(n + 1, np.int64)
        for index, node in enumerate(nodes):
            cells = node.shape[0] * node.shape[1]
            self.voff[index + 1] = self.voff[index] + cells
            self.coff[index + 1] = self.coff[index] + (0 if node.leaf is not None else cells)
            self.aoff[index + 1] = self.aoff[index] + len(node.acts)
            self.roff[index + 1] = self.roff[index] + (
                0 if node.leaf is not None else node.legal.size)
            self.poff[index + 1] = self.poff[index] + node.shape[0] + node.shape[1]

        self.value = np.zeros(self.voff[-1], dtype)
        self.chance = np.zeros(self.coff[-1], dtype)
        self.legal = np.zeros(self.roff[-1], np.bool_)
        self.regret = np.zeros(self.roff[-1], dtype)
        self.total = np.zeros(self.roff[-1], dtype)
        self.sigma = np.zeros(self.roff[-1], dtype)
        self.score = np.zeros(self.roff[-1], dtype)
        self.reach = np.zeros(self.poff[-1], dtype)
        self.rank = np.zeros(self.aoff[-1], np.int64)
        self.kid = np.zeros(self.aoff[-1], np.int64)
        self.pts = np.zeros(self.aoff[-1], dtype)
        self.act_mask = np.zeros(self.poff[-1], np.bool_)
        self.leaf_at = np.full(n, -1, np.int64)

        for index, node in enumerate(nodes):
            if node.leaf is not None:
                got = blocks.get(node.leaf)
                if got is not None:
                    self.value[self.voff[index]:self.voff[index + 1]] = np.asarray(got).ravel()
                self.leaf_at[index] = node.leaf
                continue
            self.chance[self.coff[index]:self.coff[index + 1]] = np.asarray(node.chance).ravel()
            self.legal[self.roff[index]:self.roff[index + 1]] = node.legal.ravel()
            lo, hi = self.aoff[index], self.aoff[index + 1]
            self.rank[lo:hi] = node.acts
            self.kid[lo:hi] = node.kids
            self.pts[lo:hi] = node.points
            base = self.poff[index]
            self.act_mask[base:base + len(node.can_act)] = node.can_act
            self.act_mask[base + len(node.can_act):
                          base + len(node.can_act) + len(node.can_other)] = node.can_other

        # HOLDERS flattened: hold[hoff[held * 13 + rank] + child] -> parent
        self.hoff = np.zeros(5 * 13 + 1, np.int64)
        chunks = []
        for held in range(5):
            for rank in range(13):
                slot = held * 13 + rank
                if held in head.HOLDERS:
                    row = head.HOLDERS[held][rank].astype(np.int64)
                    chunks.append(row)
                    self.hoff[slot + 1] = self.hoff[slot] + len(row)
                else:
                    self.hoff[slot + 1] = self.hoff[slot]
        self.hold = np.concatenate(chunks) if chunks else np.zeros(0, np.int64)

    def root_value(self) -> float:
        base, span = self.coff[self.root], self.coff[self.root + 1]
        return float((self.chance[base:span]
                      * self.value[self.voff[self.root]:self.voff[self.root + 1]]).sum())


@njit(cache=True)
def _match(regret, legal, sigma, start, rows, acts):
    """Positive regret in proportion, uniform over legal cards where there is none."""
    for row in range(rows):
        total = 0.0
        live = 0
        for slot in range(acts):
            at = start + row * acts + slot
            if legal[at]:
                live += 1
                if regret[at] > 0.0:
                    total += regret[at]
        for slot in range(acts):
            at = start + row * acts + slot
            if not legal[at]:
                sigma[at] = 0.0
            elif total > 0.0:
                sigma[at] = regret[at] / total if regret[at] > 0.0 else 0.0
            else:
                sigma[at] = 1.0 / live if live else 0.0


@njit(cache=True)
def sweep(order, root, rows, cols, turn, held, leafy, award, pass_to, reset_to,
          voff, coff, aoff, roff, poff, value, chance, legal, regret, total, sigma, score,
          reach, rank, kid, pts, act_mask, hoff, hold, learn, seat):
    """
    One pass. `learn` writes regrets; `seat >= 0` makes it a best response for that seat instead.

    Strategies and reach go forward, values and regrets come back. Split because the tree is a DAG:
    a node's value is the same however it was reached, and the counterfactual weights add.
    """
    n = len(rows)
    for i in range(len(reach)):
        reach[i] = 0.0
    base = poff[root]
    for r in range(rows[root]):
        reach[base + r] = 1.0
    for c in range(cols[root]):
        reach[base + rows[root] + c] = 1.0

    # ---- forward: strategy, then reach into the children
    for step in range(n):
        i = order[step]
        if leafy[i]:
            continue
        acts = aoff[i + 1] - aoff[i]
        mine = held[i]
        count = rows[i] if turn[i] == 0 else cols[i]
        if learn:
            _match(regret, legal, sigma, roff[i], count, acts)
        rp, rd = poff[i], poff[i] + rows[i]
        responder = turn[i] == seat
        for slot in range(acts):
            child = kid[aoff[i] + slot]
            hb = hoff[mine * 13 + rank[aoff[i] + slot]]
            span = rows[child] if turn[i] == 0 else cols[child]
            cp, cd = poff[child], poff[child] + rows[child]
            for k in range(span):
                parent = hold[hb + k]
                share = 1.0 if responder else sigma[roff[i] + parent * acts + slot]
                if turn[i] == 0:
                    reach[cp + k] += reach[rp + parent] * share
                else:
                    reach[cd + k] += reach[rd + parent] * share
            if turn[i] == 0:
                for c in range(cols[i]):
                    reach[cd + c] += reach[rd + c]
            else:
                for r in range(rows[i]):
                    reach[cp + r] += reach[rp + r]

        able = act_mask[poff[i]:poff[i] + count]
        other = act_mask[poff[i] + count:poff[i] + rows[i] + cols[i]]
        blocked = False
        for k in range(count):
            if not able[k]:
                blocked = True
        if blocked:
            # A stuck seat says go and the *other* seat is asked next, so all of the blocked mass
            # goes to `pass_to` and nowhere else. If that seat is stuck too it is `pass_to` that
            # resets, one hop later and to the same node.
            #
            # Splitting it here instead -- pass when the other seat can act, reset when it cannot --
            # is what the value pass does, and there it is right, because a value *selects* and both
            # routes carry the same number. Reach **accumulates**: `reset_to` was receiving the same
            # mass twice, once directly and once through `pass_to`, and leaf mass read 1.062 rather
            # than 1. Measured as exactly 2x on every post-reset leaf of a hand that gos (§18.6 W6).
            target = pass_to[i] if pass_to[i] >= 0 else reset_to[i]
            if target >= 0:
                tp, td = poff[target], poff[target] + rows[target]
                if turn[i] == 0:
                    for r in range(rows[i]):
                        if not able[r]:
                            reach[tp + r] += reach[rp + r]
                    for c in range(cols[i]):
                        reach[td + c] += reach[rd + c]
                else:
                    for c in range(cols[i]):
                        if not able[c]:
                            reach[td + c] += reach[rd + c]
                    for r in range(rows[i]):
                        reach[tp + r] += reach[rp + r]

    # ---- backward: values, then regrets
    for step in range(n - 1, -1, -1):
        i = order[step]
        if leafy[i]:
            continue
        acts = aoff[i + 1] - aoff[i]
        mine = held[i]
        count = rows[i] if turn[i] == 0 else cols[i]
        wide = cols[i] if turn[i] == 0 else rows[i]
        vb = voff[i]
        for c in range(rows[i] * cols[i]):
            value[vb + c] = 0.0
        responder = turn[i] == seat
        if responder:
            for c in range(roff[i], roff[i + 1]):
                score[c] = -1.0e18

        for slot in range(acts):
            child = kid[aoff[i] + slot]
            hb = hoff[mine * 13 + rank[aoff[i] + slot]]
            span = rows[child] if turn[i] == 0 else cols[child]
            signed = pts[aoff[i] + slot] if turn[i] == 0 else -pts[aoff[i] + slot]
            for k in range(span):
                parent = hold[hb + k]
                share = sigma[roff[i] + parent * acts + slot]
                acc = 0.0
                for w in range(wide):
                    if turn[i] == 0:
                        got = value[voff[child] + k * cols[child] + w] + signed
                        if responder:
                            acc += chance[coff[i] + parent * cols[i] + w] \
                                * reach[poff[i] + rows[i] + w] * got
                        else:
                            value[vb + parent * cols[i] + w] += share * got
                    else:
                        got = value[voff[child] + w * cols[child] + k] + signed
                        if responder:
                            acc -= chance[coff[i] + w * cols[i] + parent] \
                                * reach[poff[i] + w] * got
                        else:
                            value[vb + w * cols[i] + parent] += share * got
                if responder and legal[roff[i] + parent * acts + slot]:
                    score[roff[i] + parent * acts + slot] = acc

        if responder:
            for slot in range(acts):
                child = kid[aoff[i] + slot]
                hb = hoff[mine * 13 + rank[aoff[i] + slot]]
                span = rows[child] if turn[i] == 0 else cols[child]
                signed = pts[aoff[i] + slot] if turn[i] == 0 else -pts[aoff[i] + slot]
                for k in range(span):
                    parent = hold[hb + k]
                    best = -1.0e18
                    pick = -1
                    for other_slot in range(acts):
                        got = score[roff[i] + parent * acts + other_slot]
                        if got > best:
                            best = got
                            pick = other_slot
                    if pick != slot:
                        continue
                    for w in range(wide):
                        if turn[i] == 0:
                            value[vb + parent * cols[i] + w] = \
                                value[voff[child] + k * cols[child] + w] + signed
                        else:
                            value[vb + w * cols[i] + parent] = \
                                value[voff[child] + w * cols[child] + k] + signed

        able = act_mask[poff[i]:poff[i] + count]
        other = act_mask[poff[i] + count:poff[i] + rows[i] + cols[i]]
        for k in range(count):
            if able[k]:
                continue
            for w in range(wide):
                take = pass_to[i] if (pass_to[i] >= 0 and other[w]) else reset_to[i]
                extra = 0.0 if (pass_to[i] >= 0 and other[w]) else award[i]
                if take < 0:
                    continue
                if turn[i] == 0:
                    value[vb + k * cols[i] + w] = value[voff[take] + k * cols[i] + w] + extra
                else:
                    value[vb + w * cols[i] + k] = value[voff[take] + w * cols[i] + k] + extra

        if not learn or responder:
            continue
        rp, rd = poff[i], poff[i] + rows[i]
        for slot in range(acts):
            child = kid[aoff[i] + slot]
            hb = hoff[mine * 13 + rank[aoff[i] + slot]]
            span = rows[child] if turn[i] == 0 else cols[child]
            signed = pts[aoff[i] + slot] if turn[i] == 0 else -pts[aoff[i] + slot]
            for k in range(span):
                parent = hold[hb + k]
                acc = 0.0
                for w in range(wide):
                    if turn[i] == 0:
                        cell = parent * cols[i] + w
                        got = value[voff[child] + k * cols[child] + w] + signed
                        acc += chance[coff[i] + cell] * reach[rd + w] * (got - value[vb + cell])
                    else:
                        cell = w * cols[i] + parent
                        got = value[voff[child] + w * cols[child] + k] + signed
                        # every value is a differential to the *pone*; the dealer maximises its own
                        # side, so its regret is the negation
                        acc -= chance[coff[i] + cell] * reach[rp + w] * (got - value[vb + cell])
                regret[roff[i] + parent * acts + slot] += acc
        own = rp if turn[i] == 0 else rd
        for k in range(count):
            for slot in range(acts):
                at = roff[i] + k * acts + slot
                total[at] += reach[own + k] * sigma[at]


def load(flat: Flat, fixed: dict) -> None:
    """Write a per-node strategy into the flat arrays."""
    for index, block in fixed.items():
        flat.sigma[flat.roff[index]:flat.roff[index + 1]] = np.asarray(block).ravel()


def run(flat: Flat, learn: bool = False, seat: int = -1) -> float:
    """One pass; returns the root value."""
    sweep(flat.order, flat.root, flat.rows, flat.cols, flat.turn, flat.held, flat.leafy,
          flat.award, flat.pass_to, flat.reset_to, flat.voff, flat.coff, flat.aoff, flat.roff,
          flat.poff, flat.value, flat.chance, flat.legal, flat.regret, flat.total, flat.sigma,
          flat.score, flat.reach, flat.rank, flat.kid, flat.pts, flat.act_mask, flat.hoff,
          flat.hold, learn, seat)
    return flat.root_value()


def average(flat: Flat, nodes) -> dict:
    """The averaged strategy, in the per-node form `head.py` consumes."""
    out = {}
    for index, node in enumerate(nodes):
        if node.leaf is not None:
            continue
        block = flat.total[flat.roff[index]:flat.roff[index + 1]].reshape(node.legal.shape)
        out[index] = head.matching(block, node.legal)
    return out


def solve(flat: Flat, nodes, iterations: int = 150) -> dict:
    """Regret matching to an average strategy, entirely in the kernel."""
    flat.regret[:] = 0.0
    flat.total[:] = 0.0
    for _ in range(iterations):
        run(flat, learn=True)
    return average(flat, nodes)


def exploitability(flat: Flat, fixed: dict) -> tuple[float, float, float]:
    """`(pone gain, dealer gain, value)`, all three passes compiled."""
    load(flat, fixed)
    live = run(flat)
    load(flat, fixed)
    best_pone = run(flat, seat=PONE)
    load(flat, fixed)
    best_dealer = run(flat, seat=DEALER)
    return best_pone - live, live - best_dealer, live


def refresh_chance(flat: Flat, nodes) -> None:
    """
    Copy the tree's chance blocks back into the flat arrays after `head.rechance`.

    The `Flat` holds its own copy so the inner loops touch no Python object, which means a keep
    joint changed on the nodes is not a keep joint the kernel can see until it is brought across.
    """
    for index, node in enumerate(nodes):
        if node.leaf is not None:
            continue
        flat.chance[flat.coff[index]:flat.coff[index + 1]] = np.asarray(node.chance).ravel()

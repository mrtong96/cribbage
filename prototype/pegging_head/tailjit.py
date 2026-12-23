"""
A compiled CFR pass for the tail subgames.

`head4.descend` costs about 1.1 seconds an iteration on a 43,825-node subgame, and the arithmetic in
one is only about 109,000 matrix cells -- **two and a half cells a node**. Nearly all of that second
is numpy dispatch and Python frame overhead, paid 43,825 times to do almost nothing each time. That
is a different bottleneck from `fast.py`'s, and it wants a different fix.

**Which of `fast.py`'s tricks carry over, and which do not.**

* *int64 bit keys* -- **no.** They made a memo lookup cheap, and a vector CFR has no memo: the tree
  is built once and addressed by integer node id. There is nothing to hash.
* *the flat open-addressed memo* -- **no**, for the same reason.
* *hoisting `typed.List` reads out of the inner loop* -- **yes, in spirit and it is the whole
  design.** That fix mattered because touching a refcounted container per iteration serialises
  threads on one cache line. Here the answer is to never have such a container: the tree is
  flattened into plain contiguous arrays with offset indices, structure-of-arrays throughout, so no
  Python object is touched inside the pass at all.
* *avoiding per-node allocation* -- **yes.** Every buffer is allocated once and reused.

**One semantic difference from `head4.descend`, and it is a fix rather than a port.** The tree is a
DAG -- nodes are merged when they share a key -- and `descend` recurses, so a shared node is visited
once per parent and its regret is updated between visits, making later visits read a strategy the
iteration already moved. Values do not depend on the reach, so a node's value is the same by every
route, and the counterfactual weights add: the correct pass computes each strategy once, accumulates
reach over parents, and updates every regret at the end. That is what this does.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from prototype.pegging_head import head4

PONE, DEALER = 0, 1


def order_of(sub, root):
    """Topological order, parents first. Asserts the DAG really is acyclic."""
    colour = np.zeros(len(sub), np.int8)
    out = []

    def walk(index):
        stack = [(index, False)]
        while stack:
            node, done = stack.pop()
            if done:
                colour[node] = 2
                out.append(node)
                continue
            if colour[node] == 2:
                continue
            assert colour[node] != 1, 'cycle in the subgame tree'
            colour[node] = 1
            stack.append((node, True))
            here = sub[node]
            kids = list(here.kids)
            if here.pass_to >= 0:
                kids.append(here.pass_to)
            if here.reset_to >= 0:
                kids.append(here.reset_to)
            for kid in kids:
                if colour[kid] != 2:
                    stack.append((kid, False))

    walk(root)
    return np.array(out[::-1], dtype=np.int64)      # parents before children


class Flat:
    """The subgame as plain arrays. Nothing here is a Python object once the pass starts."""

    def __init__(self, sub, root, blocks):
        n = len(sub)
        self.order = order_of(sub, root)
        self.root = root
        self.rows = np.array([x.shape[0] for x in sub], np.int64)
        self.cols = np.array([x.shape[1] for x in sub], np.int64)
        self.turn = np.array([x.turn for x in sub], np.int64)
        self.held = np.array([head4.KEPT - len(x.laid[x.turn]) for x in sub], np.int64)
        self.other = np.array([head4.KEPT - len(x.laid[1 - x.turn]) for x in sub], np.int64)
        self.leafy = np.array([x.leaf is not None for x in sub], np.bool_)
        self.award = np.array([x.award for x in sub], np.float64)
        self.pass_to = np.array([x.pass_to for x in sub], np.int64)
        self.reset_to = np.array([x.reset_to for x in sub], np.int64)

        self.voff = np.zeros(n + 1, np.int64)
        self.coff = np.zeros(n + 1, np.int64)
        self.aoff = np.zeros(n + 1, np.int64)
        self.roff = np.zeros(n + 1, np.int64)
        self.poff = np.zeros(n + 1, np.int64)
        self.qoff = np.zeros(n + 1, np.int64)
        for i, x in enumerate(sub):
            cells = x.shape[0] * x.shape[1]
            self.voff[i + 1] = self.voff[i] + cells
            self.coff[i + 1] = self.coff[i] + cells
            self.aoff[i + 1] = self.aoff[i] + len(x.acts)
            self.roff[i + 1] = self.roff[i] + (0 if x.leaf is not None
                                               else x.legal.shape[0] * x.legal.shape[1])
            self.poff[i + 1] = self.poff[i] + x.shape[0] + x.shape[1]
            self.qoff[i + 1] = self.qoff[i] + len(x.acts) * cells

        self.value = np.zeros(self.voff[-1])
        self.chance = np.zeros(self.coff[-1])
        self.legal = np.zeros(self.roff[-1], np.bool_)
        self.regret = np.zeros(self.roff[-1])
        self.total = np.zeros(self.roff[-1])
        self.sigma = np.zeros(self.roff[-1])
        self.reach = np.zeros(self.poff[-1])
        # `qbuf` is scratch: the backward pass fills a node's action values and consumes them
        # before moving on, so one buffer at the widest node does. Sizing it per node summed to
        # gigabytes on the worst subgames and cost far more in cache than it ever saved.
        widest = 0
        for i, x in enumerate(sub):
            widest = max(widest, len(x.acts) * x.shape[0] * x.shape[1])
        self.qbuf = np.zeros(max(widest, 1))
        self.score = np.zeros(self.roff[-1])
        self.rank = np.zeros(self.aoff[-1], np.int64)
        self.kid = np.zeros(self.aoff[-1], np.int64)
        self.pts = np.zeros(self.aoff[-1], np.float64)
        self.act_mask = np.zeros(self.poff[-1], np.bool_)      # can_act then can_other, per node

        for i, x in enumerate(sub):
            self.chance[self.coff[i]:self.coff[i + 1]] = np.asarray(x.chance).ravel()
            if x.leaf is not None:
                got = blocks.get(x.offset)
                if got is not None:
                    self.value[self.voff[i]:self.voff[i + 1]] = np.asarray(got).ravel()
                continue
            self.legal[self.roff[i]:self.roff[i + 1]] = x.legal.ravel()
            a, b = self.aoff[i], self.aoff[i + 1]
            self.rank[a:b] = x.acts
            self.kid[a:b] = x.kids
            self.pts[a:b] = x.points
            # can_act sits first, can_other straight after. Together they are exactly rows+cols
            # long: the acting seat's mask covers one axis of the matrix and the other seat's the
            # other, whichever way round the turn puts them.
            base = self.poff[i]
            self.act_mask[base:base + len(x.can_act)] = x.can_act
            self.act_mask[base + len(x.can_act):
                          base + len(x.can_act) + len(x.can_other)] = x.can_other
            assert len(x.can_act) + len(x.can_other) == self.rows[i] + self.cols[i]

        # HOLDERS, flattened: hold[hoff[held * 13 + rank] + child] -> parent
        self.hoff = np.zeros(5 * 13 + 1, np.int64)
        chunks = []
        for held in range(5):
            for rank in range(13):
                slot = held * 13 + rank
                if held in head4.HOLDERS:
                    row = head4.HOLDERS[held][rank]
                    chunks.append(row.astype(np.int64))
                    self.hoff[slot + 1] = self.hoff[slot] + len(row)
                else:
                    self.hoff[slot + 1] = self.hoff[slot]
        self.hold = (np.concatenate(chunks) if chunks else np.zeros(0, np.int64)).astype(np.int64)


@njit(cache=True)
def matching(regret, legal, sigma, start, rows, acts):
    """Positive regret in proportion, uniform over legal actions where there is none."""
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
          voff, coff, aoff, roff, poff, qoff, value, chance, legal, regret, total, sigma,
          reach, qbuf, rank, kid, pts, act_mask, hoff, hold, learn):
    """
    One CFR pass: strategies and reach forward, values and regrets back.

    Split in two because the tree is a DAG. A node's value is the same however it was reached, so it
    is computed once; the counterfactual weights are what differ by route, and those add.
    """
    n = len(rows)
    for i in range(len(reach)):
        reach[i] = 0.0
    base = poff[root]
    for r in range(rows[root]):
        reach[base + r] = 1.0
    for c in range(cols[root]):
        reach[base + rows[root] + c] = 1.0

    # ---- forward: strategy, then push reach into the children
    for step in range(n):
        i = order[step]
        if leafy[i]:
            continue
        acts = aoff[i + 1] - aoff[i]
        mine = held[i]
        count = rows[i] if turn[i] == 0 else cols[i]
        if learn:
            matching(regret, legal, sigma, roff[i], count, acts)
        rp = poff[i]
        rd = poff[i] + rows[i]
        for slot in range(acts):
            child = kid[aoff[i] + slot]
            hb = hoff[mine * 13 + rank[aoff[i] + slot]]
            span = (rows[child] if turn[i] == 0 else cols[child])
            cp = poff[child]
            cd = poff[child] + rows[child]
            for k in range(span):
                parent = hold[hb + k]
                share = sigma[roff[i] + parent * acts + slot]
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

        # the go: the acting seat reaches the pass or the reset only where it cannot lay, and which
        # of the two depends on whether the *other* seat can carry on
        able = act_mask[poff[i]:poff[i] + count]
        other = act_mask[poff[i] + count:poff[i] + rows[i] + cols[i]]
        blocked = False
        for k in range(count):
            if not able[k]:
                blocked = True
        if blocked:
            for target, wants in ((pass_to[i], True), (reset_to[i], False)):
                if target < 0:
                    continue
                tp = poff[target]
                td = poff[target] + rows[target]
                if turn[i] == 0:
                    for r in range(rows[i]):
                        if not able[r]:
                            reach[tp + r] += reach[rp + r]
                    for c in range(cols[i]):
                        if other[c] == wants:
                            reach[td + c] += reach[rd + c]
                else:
                    for c in range(cols[i]):
                        if not able[c]:
                            reach[td + c] += reach[rd + c]
                    for r in range(rows[i]):
                        if other[r] == wants:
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

        for slot in range(acts):
            child = kid[aoff[i] + slot]
            hb = hoff[mine * 13 + rank[aoff[i] + slot]]
            span = rows[child] if turn[i] == 0 else cols[child]
            signed = pts[aoff[i] + slot] if turn[i] == 0 else -pts[aoff[i] + slot]
            qb = slot * rows[i] * cols[i]
            for k in range(span):
                parent = hold[hb + k]
                share = sigma[roff[i] + parent * acts + slot]
                for w in range(wide):
                    if turn[i] == 0:
                        got = value[voff[child] + k * cols[child] + w] + signed
                        qbuf[qb + parent * cols[i] + w] = got
                        value[vb + parent * cols[i] + w] += share * got
                    else:
                        got = value[voff[child] + w * cols[child] + k] + signed
                        qbuf[qb + w * cols[i] + parent] = got
                        value[vb + w * cols[i] + parent] += share * got

        able = act_mask[poff[i]:poff[i] + count]
        other = act_mask[poff[i] + count:poff[i] + rows[i] + cols[i]]
        for k in range(count):
            if able[k]:
                continue                       # this holding laid a card; the blend is for the rest
            for w in range(wide):
                pick = pass_to[i] if (pass_to[i] >= 0 and other[w]) else reset_to[i]
                extra = 0.0 if (pass_to[i] >= 0 and other[w]) else award[i]
                if pick < 0:
                    continue
                if turn[i] == 0:
                    value[vb + k * cols[i] + w] = value[voff[pick] + k * cols[i] + w] + extra
                else:
                    value[vb + w * cols[i] + k] = value[voff[pick] + w * cols[i] + k] + extra

        if not learn:
            continue
        rp = poff[i]
        rd = poff[i] + rows[i]
        for slot in range(acts):
            hb = hoff[mine * 13 + rank[aoff[i] + slot]]
            child = kid[aoff[i] + slot]
            span = rows[child] if turn[i] == 0 else cols[child]
            qb = slot * rows[i] * cols[i]
            for k in range(span):
                parent = hold[hb + k]
                acc = 0.0
                for w in range(wide):
                    if turn[i] == 0:
                        cell = parent * cols[i] + w
                        weight = chance[coff[i] + cell] * reach[rd + w]
                        acc += weight * (qbuf[qb + cell] - value[vb + cell])
                    else:
                        cell = w * cols[i] + parent
                        weight = chance[coff[i] + cell] * reach[rp + w]
                        acc -= weight * (qbuf[qb + cell] - value[vb + cell])
                regret[roff[i] + parent * acts + slot] += acc
        own = rp if turn[i] == 0 else rd
        for k in range(count):
            for slot in range(acts):
                at = roff[i] + k * acts + slot
                total[at] += reach[own + k] * sigma[at]


@njit(cache=True)
def best_response(order, root, seat, rows, cols, turn, held, leafy, award, pass_to, reset_to,
                  voff, coff, aoff, roff, poff, qoff, value, chance, legal, sigma,
                  reach, qbuf, score, rank, kid, pts, act_mask, hoff, hold):
    """
    `seat`'s best response against `sigma`, written into `value`.

    **The choice is made once per information set, on the reach summed over every route to it.**
    That is the whole difference from recursing: a node the DAG merged is one information set, and a
    responder that re-chose per route would be reading how it got there, which is not something it
    can see. `head4.respond` recurses and does exactly that, so it can only over-state.
    """
    n = len(rows)
    for i in range(len(reach)):
        reach[i] = 0.0
    base = poff[root]
    for r in range(rows[root]):
        reach[base + r] = 1.0
    for c in range(cols[root]):
        reach[base + rows[root] + c] = 1.0

    for step in range(n):
        i = order[step]
        if leafy[i]:
            continue
        acts = aoff[i + 1] - aoff[i]
        mine = held[i]
        count = rows[i] if turn[i] == 0 else cols[i]
        rp = poff[i]
        rd = poff[i] + rows[i]
        for slot in range(acts):
            child = kid[aoff[i] + slot]
            hb = hoff[mine * 13 + rank[aoff[i] + slot]]
            span = rows[child] if turn[i] == 0 else cols[child]
            cp = poff[child]
            cd = poff[child] + rows[child]
            for k in range(span):
                parent = hold[hb + k]
                # the responder's own reach is not discounted by its strategy: these are
                # counterfactual values, weighted by chance and the opponent only
                share = 1.0 if turn[i] == seat else sigma[roff[i] + parent * acts + slot]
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
            for target, wants in ((pass_to[i], True), (reset_to[i], False)):
                if target < 0:
                    continue
                tp = poff[target]
                td = poff[target] + rows[target]
                if turn[i] == 0:
                    for r in range(rows[i]):
                        if not able[r]:
                            reach[tp + r] += reach[rp + r]
                    for c in range(cols[i]):
                        if other[c] == wants:
                            reach[td + c] += reach[rd + c]
                else:
                    for c in range(cols[i]):
                        if not able[c]:
                            reach[td + c] += reach[rd + c]
                    for r in range(rows[i]):
                        if other[r] == wants:
                            reach[tp + r] += reach[rp + r]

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
        for c in range(roff[i], roff[i + 1]):
            score[c] = -1.0e18

        for slot in range(acts):
            child = kid[aoff[i] + slot]
            hb = hoff[mine * 13 + rank[aoff[i] + slot]]
            span = rows[child] if turn[i] == 0 else cols[child]
            signed = pts[aoff[i] + slot] if turn[i] == 0 else -pts[aoff[i] + slot]
            qb = slot * rows[i] * cols[i]
            for k in range(span):
                parent = hold[hb + k]
                acc = 0.0
                for w in range(wide):
                    if turn[i] == 0:
                        cell = parent * cols[i] + w
                        got = value[voff[child] + k * cols[child] + w] + signed
                        qbuf[qb + cell] = got
                        acc += chance[coff[i] + cell] * reach[poff[i] + rows[i] + w] * got
                    else:
                        cell = w * cols[i] + parent
                        got = value[voff[child] + w * cols[child] + k] + signed
                        qbuf[qb + cell] = got
                        acc += chance[coff[i] + cell] * reach[poff[i] + w] * got
                if turn[i] == seat and legal[roff[i] + parent * acts + slot]:
                    score[roff[i] + parent * acts + slot] = acc if seat == 0 else -acc

        for slot in range(acts):
            hb = hoff[mine * 13 + rank[aoff[i] + slot]]
            child = kid[aoff[i] + slot]
            span = rows[child] if turn[i] == 0 else cols[child]
            qb = slot * rows[i] * cols[i]
            for k in range(span):
                parent = hold[hb + k]
                if turn[i] == seat:
                    best = -1.0e18
                    pick = -1
                    for other_slot in range(acts):
                        got = score[roff[i] + parent * acts + other_slot]
                        if got > best:
                            best = got
                            pick = other_slot
                    if pick != slot:
                        continue
                    share = 1.0
                else:
                    share = sigma[roff[i] + parent * acts + slot]
                    if share <= 0.0:
                        continue
                for w in range(wide):
                    cell = parent * cols[i] + w if turn[i] == 0 else w * cols[i] + parent
                    if turn[i] == seat:
                        value[vb + cell] = qbuf[qb + cell]
                    else:
                        value[vb + cell] += share * qbuf[qb + cell]

        able = act_mask[poff[i]:poff[i] + count]
        other = act_mask[poff[i] + count:poff[i] + rows[i] + cols[i]]
        for k in range(count):
            if able[k]:
                continue
            for w in range(wide):
                pick = pass_to[i] if (pass_to[i] >= 0 and other[w]) else reset_to[i]
                extra = 0.0 if (pass_to[i] >= 0 and other[w]) else award[i]
                if pick < 0:
                    continue
                if turn[i] == 0:
                    value[vb + k * cols[i] + w] = value[voff[pick] + k * cols[i] + w] + extra
                else:
                    value[vb + w * cols[i] + k] = value[voff[pick] + w * cols[i] + k] + extra


def pack(flat, seat=None, learn=False):
    """Call the right kernel with `flat`'s arrays. `seat` selects the best-response pass."""
    common = (flat.order, flat.root)
    tail = (flat.rows, flat.cols, flat.turn, flat.held, flat.leafy, flat.award, flat.pass_to,
            flat.reset_to, flat.voff, flat.coff, flat.aoff, flat.roff, flat.poff, flat.qoff,
            flat.value, flat.chance, flat.legal)
    if seat is None:
        sweep(*common, *tail, flat.regret, flat.total, flat.sigma, flat.reach, flat.qbuf,
              flat.rank, flat.kid, flat.pts, flat.act_mask, flat.hoff, flat.hold, learn)
    else:
        best_response(flat.order, flat.root, seat, *tail[:-1], flat.legal, flat.sigma,
                      flat.reach, flat.qbuf, flat.score, flat.rank, flat.kid, flat.pts,
                      flat.act_mask, flat.hoff, flat.hold)
    return float((flat.chance[flat.coff[flat.root]:flat.coff[flat.root + 1]]
                  * flat.value[flat.voff[flat.root]:flat.voff[flat.root + 1]]).sum())


def load(flat, sub, fixed):
    for i, x in enumerate(sub):
        if x.leaf is None:
            flat.sigma[flat.roff[i]:flat.roff[i + 1]] = fixed[i].ravel()


def gap(flat, sub, fixed):
    """`(exploitability, value)` for `fixed`, entirely in the kernel."""
    load(flat, sub, fixed)
    live = pack(flat)
    load(flat, sub, fixed)
    bp = pack(flat, seat=PONE)
    load(flat, sub, fixed)
    bd = pack(flat, seat=DEALER)
    return (bp - live) + (live - bd), live

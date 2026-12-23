"""
Solving plies one to four exactly, against a frozen tail (DESIGN.md §18.5 V3).

The window is small enough to solve outright — **1,820 lead information sets and about 24,000 for
the answer**, enumerated rather than sampled. That is the whole reason to cut here. v3 §6.9.2 solved
an opening by sampling between 1.3% and 8.5% of its keys, and §6.9.3's table records the result:
in-sample `δ₂` fell from 0.2150 to 0.1293 while **held-out never improved on any row**. What it
bought was memorisation. A window covered completely has no held-out number distinct from its
in-sample one, because nothing was sampled.

**Vector-form regret matching.** Every holding sits at the same public node, so one pass updates
every information set at once. The chance node is the joint over the two keeps, carried in full
rather than factorised — the hands are *not* independent, since a card in one is not in the other.

**The go is a mask, not a public branch.** Whether a seat acts depends on the cards it holds, so at
one node some holdings lay and some pass, and which of those two continuations applies depends on
the *other* seat's holding as well. That cannot be an edge in a public tree; it is a `where` over
the matrix. A two-ply window never meets this — after one lay the count is at most ten — which is
why cutting at four plies is a different problem from cutting at two.

**Nodes are routes, not positions.** The chance block gathers the deal joint through each seat's
keep, and a keep is its current holding plus what it has already laid. Two paths reaching the same
position by laying different cards have different keeps, so they are different nodes even where
they share a leaf.

**The chance blocks are `float32`.** They are 516 million cells across the tree and the largest
thing a solve holds -- 4.13 GB at double precision against 2.07 -- and the kernel copies them into a
`float32` array regardless, so the width bought nothing but memory. Memory is what caps the sweep's
parallelism (§18.6), and the cost is a relative 1e-7 on a chance that is itself a measured
distribution.

**Flush bits are zero here.** `tail_table.py` carries them, and this reads the plain sub-block of
what it built. Carrying them through the head as well would take the root chance block from 1,820
to 2,535 a side, and the tree from about 6.7 GB to 13 GB, for a marginal that is small and the same
on both sides of every comparison this makes. It is a simplification and not a free one, so it is
named here rather than left to be discovered.
"""
from __future__ import annotations

import time
from collections import Counter
from itertools import combinations_with_replacement

import numpy as np

from version_4.src.pegging import tail, window
from version_4.src.pegging.key import HELD
from version_4.src.rules.cards import MAX_PIPS, RANKS
from version_4.src.rules.pegging import MAX_COUNT, PER_GO

PONE, DEALER = 0, 1

#: holdings ignoring the flush bit, which is `window.holdings`' leading block
PLAIN = {n: list(combinations_with_replacement(range(len(RANKS)), n)) for n in range(HELD + 1)}
WHERE = {n: {hand: index for index, hand in enumerate(PLAIN[n])} for n in PLAIN}


def holders(n: int) -> np.ndarray:
    """
    `[rank, child index] -> parent index`: which `n`-card holding becomes that `(n-1)`-card one.

    A bijection for every rank — an `n`-card multiset containing `r` is an `(n-1)`-card multiset
    with `r` added — and it is what keeps a pass proportional to the matrices rather than to the
    keeps. Every gather and scatter in this module is this map.
    """
    out = np.zeros((len(RANKS), len(PLAIN[n - 1])), dtype=np.int32)
    for rank in range(len(RANKS)):
        for child, hand in enumerate(PLAIN[n - 1]):
            out[rank, child] = WHERE[n][tuple(sorted(hand + (rank,)))]
    return out


HOLDERS = {n: holders(n) for n in (1, 2, 3, 4)}


def playable_mask(n: int, count: int) -> np.ndarray:
    """Whether each `n`-card holding has any card that fits under thirty-one."""
    room = MAX_COUNT - count
    return np.array([any(window.PIPS[rank] <= room for rank in hand) for hand in PLAIN[n]])


class Node:
    """One public position, with everything a pass needs precomputed."""

    __slots__ = ('series', 'count', 'turn', 'last', 'said_go', 'laid', 'fresh', 'depth', 'shape',
                 'chance', 'acts', 'kids', 'points', 'can_act', 'can_other', 'pass_to',
                 'reset_to', 'leaf', 'award', 'legal')

    def __init__(self, series, count, turn, last, said_go, laid, fresh=0):
        self.series = series
        self.count = count
        self.turn = turn
        self.last = last
        self.said_go = said_go
        self.laid = laid
        # a pass *just* happened, with nothing laid since. `said_go` cannot say this: it survives a
        # lay, because that is what the trained key was built to see (§9.1). Two passes in a row
        # with no card between them is the one thing that cannot happen — the pass was taken
        # because the other seat could answer — and without this flag the public tree cycles.
        self.fresh = fresh
        self.depth = len(laid[0]) + len(laid[1])
        self.shape = (len(PLAIN[HELD - len(laid[0])]), len(PLAIN[HELD - len(laid[1])]))
        self.acts: list[int] = []
        self.kids: list[int] = []
        self.points: list[int] = []
        self.pass_to = -1
        self.reset_to = -1
        self.leaf = None
        self.award = 0.0

    def key(self):
        return (self.series, self.count, self.turn, self.last, self.said_go, self.laid, self.fresh)

    def value_key(self):
        """The `window.Value` this position is, which is how a leaf finds its table row."""
        return (self.series, self.count, self.turn, self.last, self.said_go,
                (HELD - len(self.laid[0]), HELD - len(self.laid[1])))


def served_keeps(peg_ev: np.ndarray = None) -> np.ndarray:
    """
    `(1820, 2)` `P(keep class | seat)` under the discard the served model plays.

    Summed over the node table rather than sampled, so it is exact for the policy it describes.
    **This belongs on the discard side and moves there when V6 closes the loop** — at that point the
    keep distribution is an output of `DiscardSolver.solve`, not something reconstructed here.
    """
    from version_4.src.discard.nodes import nodes as discard_nodes
    from version_4.src.discard.serving import throw_distribution

    table = discard_nodes()
    cumulative = throw_distribution(0.0, peg_ev=peg_ev)
    weight = table.weight.astype(np.float64)
    out = np.zeros((len(PLAIN[HELD]), 2))
    for seat in range(2):
        chances = np.diff(cumulative[seat], axis=1, prepend=0.0)
        for throw in range(chances.shape[1]):
            np.add.at(out[:, seat], table.keep_index[:, throw].astype(np.intp),
                      weight * chances[:, throw])
    return out / out.sum(axis=0, keepdims=True)


def joint(keep_dist: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """
    `J[pone keep, dealer keep]` — how often a deal puts these two holdings opposite each other.

    Not a product of marginals: `availability` grades what one hand removes from the other, and a
    version that masked instead of reweighting would put mass on deals a deck cannot supply.

    Args:
        keep_dist: `(1820, 2)`, `P(keep class | seat)` — `discard.solve.Result.keep_dist`.
    """
    from version_4.src.pegging.exploit import availability

    keeps = PLAIN[HELD]
    share = keep_dist / keep_dist.sum(axis=0, keepdims=True)
    out = np.zeros((len(keeps), len(keeps)))
    for i, mine in enumerate(keeps):
        weight = share[i, PONE]
        if weight <= floor:
            continue
        for j, theirs in enumerate(keeps):
            room = availability(mine, theirs, 4)
            if room > 0.0:
                out[i, j] = weight * share[j, DEALER] * room
    return out / out.sum()


def rechance(nodes, weights: np.ndarray) -> None:
    """
    Point an already-built tree at a new keep joint, in place.

    The tree's *shape* does not depend on the discard — only the deal weights gathered into it do —
    so a loop that re-solves the discard every round should not pay `build` again to rediscover the
    same nodes. What changes is `chance`, and this is the gather `build` does, without the walk.

    The gather indices depend only on what a seat has laid, of which there are few distinct values,
    so they are shared rather than recomputed per node (§18.7 names the same indices as the sweep's
    largest memory lever).
    """
    keeps = WHERE[HELD]
    maps: dict = {}
    for node in nodes:
        for laid in node.laid:
            if laid not in maps:
                maps[laid] = np.array([keeps.get(tuple(sorted(hand + laid)), -1)
                                       for hand in PLAIN[HELD - len(laid)]])
        rows, cols = maps[node.laid[0]], maps[node.laid[1]]
        block = weights[np.ix_(np.maximum(rows, 0), np.maximum(cols, 0))].astype(np.float32)
        block[rows < 0, :] = 0.0
        block[:, cols < 0] = 0.0
        node.chance = block


def build(weights: np.ndarray, depth: int = 4, verbose: bool = False):
    """The public tree down to `depth` lays, with chance gathered and the go masks resolved."""
    keeps = WHERE[HELD]
    nodes: list[Node] = []
    seen: dict = {}

    def visit(series, count, turn, last, said_go, laid, fresh=0):
        node = Node(series, count, turn, last, said_go, laid, fresh)
        key = node.key()
        if key in seen:
            return seen[key]
        index = len(nodes)
        seen[key] = index
        nodes.append(node)

        held = (HELD - len(laid[0]), HELD - len(laid[1]))
        # chance: a holding plus what that seat has laid names its keep
        rows = np.array([keeps.get(tuple(sorted(hand + laid[0])), -1) for hand in PLAIN[held[0]]])
        cols = np.array([keeps.get(tuple(sorted(hand + laid[1])), -1) for hand in PLAIN[held[1]]])
        block = weights[np.ix_(np.maximum(rows, 0), np.maximum(cols, 0))].astype(np.float32)
        block[rows < 0, :] = 0.0
        block[:, cols < 0] = 0.0
        node.chance = block
        node.award = 0.0 if last < 0 else (PER_GO if last == 0 else -PER_GO)

        if node.depth == depth:
            node.leaf = node.value_key()
            return index

        node.can_act = playable_mask(held[turn], count)
        node.can_other = playable_mask(held[1 - turn], count)
        down = Counter(laid[0]) + Counter(laid[1])

        for rank in range(len(RANKS)):
            total = count + window.PIPS[rank]
            if total > MAX_COUNT or down[rank] >= 4:
                continue
            after = list(laid)
            after[turn] = laid[turn] + (rank,)          # play order, as `window.Route` keeps it
            if total == MAX_COUNT:
                opener = 1 - turn if HELD - len(after[1 - turn]) else turn
                child = visit((), 0, opener, -1, 0, (after[0], after[1]))
            else:
                child = visit(series + (rank,), total, 1 - turn, turn, said_go,
                              (after[0], after[1]))         # a lay clears `fresh`
            node.acts.append(rank)
            node.kids.append(child)
            node.points.append(tail.lay_points(series, rank))

        # a seat can only be stuck once the count passes twenty-one, since the largest card is ten
        if count > MAX_COUNT - MAX_PIPS:
            if not fresh:
                node.pass_to = visit(series, count, 1 - turn, last, 1, laid, 1)
            opener = 1 - last if last >= 0 and HELD - len(laid[1 - last]) else max(last, turn)
            # A reset drops the series, so this node and its own `pass_to` close to the same key —
            # 840 depth-three nodes carry two parents for that reason. Exact for a value, which
            # selects between the two routes; a *reach* has to take only one of them, or the same
            # mass arrives twice. See `head_kernel.sweep` and §18.6 W6.
            node.reset_to = visit((), 0, opener, -1, 0, laid)
        return index

    root = visit((), 0, PONE, -1, 0, ((), ()))
    for node in nodes:
        if node.leaf is None:
            held = HELD - len(node.laid[node.turn])
            legal = np.zeros((len(PLAIN[held]), len(node.acts)), dtype=bool)
            for slot, rank in enumerate(node.acts):
                legal[HOLDERS[held][rank], slot] = True
            node.legal = legal
    if verbose:
        counts = np.bincount([n.depth for n in nodes], minlength=depth + 1)
        print(f'{len(nodes):,} nodes: '
              + ', '.join(f'depth {d} {c:,}' for d, c in enumerate(counts)), flush=True)
    return nodes, root


def leaves(nodes, layout: tail.Layout, values: np.ndarray, verbose: bool = False) -> dict:
    """
    The plain sub-block of the tail table, one array per distinct leaf position.

    A leaf with no row is one nothing can reach — at depth four exactly one such position exists
    (§18.5 V2) — and is filled with zeros, which the chance block multiplies away.
    """
    where = {value.key(): index for index, value in enumerate(layout.values)}
    blocks: dict = {}
    started = time.perf_counter()
    for node in nodes:
        if node.leaf is None:
            continue
        row = where.get(node.leaf)
        node.leaf = row if row is not None else -1
        if row is None or row in blocks:
            continue
        dense = layout.block(values, row)
        # `float32`, which is what the artifact holds -- widening it here doubled 1.2 GB a
        # worker for no precision that existed to keep (§18.6)
        blocks[row] = dense[:node.shape[0], :node.shape[1]].astype(np.float32)
    if verbose:
        held = sum(block.nbytes for block in blocks.values())
        print(f'{len(blocks):,} leaf blocks, {held / 1e9:.2f} GB, '
              f'{time.perf_counter() - started:.0f}s', flush=True)
    return blocks


def matching(regret: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """
    Positive regret in proportion; uniform over legal cards where there is none yet.

    The divisor is guarded by *selecting* rather than by flooring. A floor of 1e-300 is fine in
    double precision and silently underflows to zero in single, so a row with no positive regret
    divides nought by nought — the `where` still picks the uniform branch, but a guard that stops
    guarding when the dtype changes is not a guard.
    """
    positive = np.where(legal, np.maximum(regret, 0.0), 0.0)
    total = positive.sum(axis=1, keepdims=True)
    flat = legal.astype(float)
    flat /= np.maximum(flat.sum(axis=1, keepdims=True), 1.0)
    return np.where(total > 0, positive / np.where(total > 0, total, 1.0), flat)


def trained(nodes, table, verbose: bool = False) -> dict:
    """The served table written out per node, which is what the frozen comparison is against."""
    policy = tail.served(table)
    started = time.perf_counter()
    out: dict = {}
    for index, node in enumerate(nodes):
        if node.leaf is not None:
            continue
        held = HELD - len(node.laid[node.turn])
        opp_left = HELD - len(node.laid[1 - node.turn])
        spread = np.zeros((len(PLAIN[held]), len(node.acts)))
        where = {rank: slot for slot, rank in enumerate(node.acts)}
        for row, hand in enumerate(PLAIN[held]):
            ranks, chances = policy(node.turn, hand, node.series, node.count, opp_left, 0,
                                    node.said_go)
            for rank, chance in zip(ranks, chances):
                slot = where.get(rank)
                if slot is not None:
                    spread[row, slot] = chance
        out[index] = spread
    if verbose:
        print(f'frozen strategy for {len(out):,} nodes in '
              f'{time.perf_counter() - started:.0f}s', flush=True)
    return out


def descend(nodes, blocks, index, pi_p, pi_d, regret, total, fixed=None) -> np.ndarray:
    """
    One node: recurse into every continuation, return `v[pone holding, dealer holding]`.

    `pi_p` and `pi_d` are each seat's *own* reach, per holding. Chance is held on the node and
    folded in only where a regret is written, which is what makes these counterfactual values
    rather than ordinary ones.
    """
    node = nodes[index]
    if node.leaf is not None:
        got = blocks.get(node.leaf)
        return got if got is not None else np.zeros(node.shape)

    turn = node.turn
    held = HELD - len(node.laid[turn])
    step = HOLDERS[held]
    sigma = fixed[index] if fixed is not None else matching(regret[index], node.legal)

    values = []
    for slot, rank in enumerate(node.acts):
        parents = step[rank]
        share = sigma[parents, slot]
        if turn == PONE:
            child = descend(nodes, blocks, node.kids[slot], pi_p[parents] * share, pi_d,
                            regret, total, fixed)
        else:
            child = descend(nodes, blocks, node.kids[slot], pi_p, pi_d[parents] * share,
                            regret, total, fixed)
        signed = node.points[slot] if turn == PONE else -node.points[slot]
        values.append(child + signed)

    out = np.zeros(node.shape)
    for slot, rank in enumerate(node.acts):
        parents = step[rank]
        share = sigma[parents, slot]
        if turn == PONE:
            out[parents, :] += share[:, None] * values[slot]
        else:
            out[:, parents] += share[None, :] * values[slot]

    stuck = ~node.can_act
    if stuck.any():
        passed = None
        if node.pass_to >= 0:
            passed = descend(nodes, blocks, node.pass_to,
                             pi_p * (stuck if turn == PONE else node.can_other),
                             pi_d * (node.can_other if turn == PONE else stuck),
                             regret, total, fixed)
        closed = node.award + descend(
            nodes, blocks, node.reset_to,
            pi_p * (stuck if turn == PONE else ~node.can_other),
            pi_d * (~node.can_other if turn == PONE else stuck), regret, total, fixed)
        if passed is None:
            blend = closed
        elif turn == PONE:
            blend = np.where(node.can_other[None, :], passed, closed)
        else:
            blend = np.where(node.can_other[:, None], passed, closed)
        if turn == PONE:
            out[stuck, :] = blend[stuck, :]
        else:
            out[:, stuck] = blend[:, stuck]

    if fixed is None:
        if turn == PONE:
            weight = node.chance * pi_d[None, :]
            for slot, rank in enumerate(node.acts):
                parents = step[rank]
                gap = values[slot] - out[parents, :]
                regret[index][parents, slot] += (weight[parents, :] * gap).sum(axis=1)
            # the average is weighted by the acting seat's *own* reach: the opponent's varies from
            # iteration to iteration, and own-reach weighting is what carries the guarantee
            total[index] += pi_p[:, None] * sigma
        else:
            weight = node.chance * pi_p[:, None]
            for slot, rank in enumerate(node.acts):
                parents = step[rank]
                # every value here is a differential to the *pone*, and the dealer maximises its own
                # side of it. Without the negation the dealer plays to lose and the iterate runs
                # away from the game's value while the convergence curve still looks reasonable.
                gap = out[:, parents] - values[slot]
                regret[index][parents, slot] += (weight[:, parents] * gap).sum(axis=0)
            total[index] += pi_d[:, None] * sigma
    return out


def respond(nodes, blocks, index, seat, pi_p, pi_d, fixed) -> np.ndarray:
    """
    `seat`'s best response against `fixed`.

    At the responder's own nodes the card is chosen per holding on the value **aggregated over the
    opponent's holdings** — a best response answers an information set, not a cell, and choosing per
    cell would be reading the opponent's cards.
    """
    node = nodes[index]
    if node.leaf is not None:
        got = blocks.get(node.leaf)
        return got if got is not None else np.zeros(node.shape)

    turn = node.turn
    held = HELD - len(node.laid[turn])
    step = HOLDERS[held]
    sigma = fixed[index]

    values = []
    for slot, rank in enumerate(node.acts):
        parents = step[rank]
        share = 1.0 if turn == seat else sigma[parents, slot]
        if turn == PONE:
            child = respond(nodes, blocks, node.kids[slot], seat, pi_p[parents] * share, pi_d,
                            fixed)
        else:
            child = respond(nodes, blocks, node.kids[slot], seat, pi_p,
                            pi_d[parents] * share, fixed)
        signed = node.points[slot] if turn == PONE else -node.points[slot]
        values.append(child + signed)

    out = np.zeros(node.shape)
    if turn == seat and node.acts:
        score = np.full(node.legal.shape, -np.inf)   # the node's own mask, not a global
        weight = node.chance * (pi_d[None, :] if turn == PONE else pi_p[:, None])
        for slot, rank in enumerate(node.acts):
            parents = step[rank]
            if turn == PONE:
                score[parents, slot] = (weight[parents, :] * values[slot]).sum(axis=1)
            else:
                score[parents, slot] = -(weight[:, parents] * values[slot]).sum(axis=0)
        pick = np.argmax(np.where(node.legal, score, -np.inf), axis=1)
        for slot, rank in enumerate(node.acts):
            parents = step[rank]
            take = pick[parents] == slot
            if turn == PONE:
                out[parents[take], :] = values[slot][take, :]
            else:
                out[:, parents[take]] = values[slot][:, take]
    else:
        for slot, rank in enumerate(node.acts):
            parents = step[rank]
            share = sigma[parents, slot]
            if turn == PONE:
                out[parents, :] += share[:, None] * values[slot]
            else:
                out[:, parents] += share[None, :] * values[slot]

    stuck = ~node.can_act
    if stuck.any():
        passed = None
        if node.pass_to >= 0:
            passed = respond(nodes, blocks, node.pass_to, seat,
                             pi_p * (stuck if turn == PONE else node.can_other),
                             pi_d * (node.can_other if turn == PONE else stuck), fixed)
        closed = node.award + respond(
            nodes, blocks, node.reset_to, seat,
            pi_p * (stuck if turn == PONE else ~node.can_other),
            pi_d * (~node.can_other if turn == PONE else stuck), fixed)
        if passed is None:
            blend = closed
        elif turn == PONE:
            blend = np.where(node.can_other[None, :], passed, closed)
        else:
            blend = np.where(node.can_other[:, None], passed, closed)
        if turn == PONE:
            out[stuck, :] = blend[stuck, :]
        else:
            out[:, stuck] = blend[:, stuck]
    return out


def value(nodes, root, blocks, fixed) -> float:
    """The pegging differential to the pone per hand, when both seats play `fixed`."""
    node = nodes[root]
    got = descend(nodes, blocks, root, np.ones(node.shape[0]), np.ones(node.shape[1]),
                  None, None, fixed)
    return float((node.chance * got).sum())


def exploitability(nodes, root, blocks, fixed) -> tuple[float, float, float]:
    """
    `(pone gain, dealer gain, value)` in points a hand.

    Zero sum, so at equilibrium the two gains cancel. Their sum is the gap, and it is reported
    rather than one seat's number because either alone says nothing about how far the pair is from
    equilibrium. Both already carry the reach of the information set they belong to.
    """
    node = nodes[root]
    ones = (np.ones(node.shape[0]), np.ones(node.shape[1]))
    live = float((node.chance * descend(nodes, blocks, root, *ones, None, None, fixed)).sum())
    best_pone = float((node.chance * respond(nodes, blocks, root, PONE, *ones, fixed)).sum())
    best_dealer = float((node.chance * respond(nodes, blocks, root, DEALER, *ones, fixed)).sum())
    return best_pone - live, live - best_dealer, live


def peg_ev(nodes, root, blocks, fixed, weights: np.ndarray) -> np.ndarray:
    """
    `(1820, 2)` mean pegging differential per keep and seat — the shape `discard/solve.py` takes.

    This is the wire §18.5 closes. `by_keep.peg_ev` produces the same quantity from sampled play and
    its docstring records that the discard solver "has always accepted and never been given" it,
    defaulting to zeros: a discard priced believing every keep pegs alike. Here it comes from the
    solved head instead, exactly rather than sampled.

    The root value matrix is already `[pone keep, dealer keep]` of the differential **to the pone**,
    so the pone's column is a chance-weighted row mean and the dealer's is the negated column mean.
    """
    node = nodes[root]
    got = descend(nodes, blocks, root, np.ones(node.shape[0]), np.ones(node.shape[1]),
                  None, None, fixed)
    out = np.zeros((len(PLAIN[HELD]), 2), dtype=np.float32)
    rows = weights.sum(axis=1)
    cols = weights.sum(axis=0)
    out[:, PONE] = np.where(rows > 0, (weights * got).sum(axis=1) / np.maximum(rows, 1e-300), 0.0)
    out[:, DEALER] = np.where(cols > 0, -(weights * got).sum(axis=0) / np.maximum(cols, 1e-300),
                              0.0)
    return out


def solve(nodes, root, blocks, iterations: int = 150, report=None) -> dict:
    """Regret matching to an average strategy, which is what converges — the iterate does not."""
    regret = {i: np.zeros_like(n.legal, dtype=float) for i, n in enumerate(nodes)
              if n.leaf is None}
    total = {i: np.zeros_like(n.legal, dtype=float) for i, n in enumerate(nodes)
             if n.leaf is None}
    node = nodes[root]
    ones = (np.ones(node.shape[0]), np.ones(node.shape[1]))
    started = time.perf_counter()
    for step in range(iterations):
        got = descend(nodes, blocks, root, *ones, regret, total)
        if report is not None and (step + 1) % report == 0:
            average = {i: matching(total[i], nodes[i].legal) for i in total}
            gp, gd, live = exploitability(nodes, root, blocks, average)
            print(f'  {step + 1:>5} iterations {time.perf_counter() - started:>6.0f}s  '
                  f'value {live:+.4f}  exploitability {gp + gd:.4f}', flush=True)
    return {i: matching(total[i], nodes[i].legal) for i in total}

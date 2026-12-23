"""
Vector-form CFR over plies 1-4, reading the depth-4 table as leaves.

`head.py` does this for a two-ply window. Four plies needs three things it did not:

**The go is a mask, not a branch.** Whether a seat can act depends on the cards it holds, so at one
public node some holdings lay, some say go, and which of *those* two continuations applies depends
on the other seat's holding as well. That cannot be a public edge; it is a `where` over the matrix.
A two-ply window never hits it -- after one lay the count is at most ten -- which is why `head.py`
could ignore it and this cannot.

**Nodes are routes, not value keys.** The chance block is the deal joint gathered through each
seat's keep, and a keep is its current holding plus the cards it has already laid. Two paths reaching
the same position by laying different cards have different keeps, so they are different nodes even
though they share a leaf.

**The bijection is used at every ply, not just the first.** An `n`-card multiset containing rank `r`
is an `(n-1)`-card multiset with `r` added, so the holdings that can play `r` line up one-for-one
with the child's holdings. Every gather and scatter here is that map, which is what keeps the pass
proportional to the matrices rather than to the keeps.

Flush bits are zero throughout, matching this prototype's stated simplification: the leaf blocks are
the plain sub-block of the variant-F table.
"""
from __future__ import annotations

import time
from collections import Counter
from itertools import combinations_with_replacement

import numpy as np

from prototype.endgame import baseline, priors
from prototype.pegging_head import head as head_mod
from prototype.pegging_head import states, table4, tail

NUM_RANKS = 13
KEPT = 4
HEAD = 4
PONE, DEALER = 0, 1

PLAIN = {n: list(combinations_with_replacement(range(NUM_RANKS), n)) for n in range(KEPT + 1)}
WHERE = {n: {hand: index for index, hand in enumerate(PLAIN[n])} for n in PLAIN}


def holders(n: int) -> np.ndarray:
    """
    `[rank, child index] -> parent index`: which `n`-card holding becomes that `(n-1)`-card one.

    A bijection for every rank, which is the whole reason the pass costs what the matrices cost.
    """
    out = np.zeros((NUM_RANKS, len(PLAIN[n - 1])), dtype=np.int32)
    for rank in range(NUM_RANKS):
        for child, hand in enumerate(PLAIN[n - 1]):
            out[rank, child] = WHERE[n][tuple(sorted(hand + (rank,)))]
    return out


HOLDERS = {n: holders(n) for n in (1, 2, 3, 4)}


def playable_mask(n: int, count: int) -> np.ndarray:
    """Whether each `n`-card holding has any card that fits under thirty-one."""
    room = tail.MAX_COUNT - count
    return np.array([any(tail.PIPS[rank] <= room for rank in hand) for hand in PLAIN[n]])


class Node:
    """One public position, with everything the pass needs precomputed."""

    __slots__ = ('series', 'count', 'turn', 'last', 'said_go', 'laid', 'depth', 'shape',
                 'chance', 'acts', 'kids', 'points', 'can_act', 'can_other', 'pass_to', 'legal',
                 'reset_to', 'leaf', 'award', 'offset', 'fresh')

    def __init__(self, series, count, turn, last, said_go, laid, fresh=0):
        self.series = series
        self.count = count
        self.turn = turn
        self.last = last
        self.said_go = said_go
        self.laid = laid
        # a pass *just* happened, with no card laid since. `said_go` cannot say this: it survives a
        # lay, because that is what the trained key was built to see. Two passes in a row with
        # nothing laid between them is the one thing that cannot happen -- the pass edge was taken
        # because the other seat could play -- and without this flag the public tree cycles.
        self.fresh = fresh
        self.depth = len(laid[0]) + len(laid[1])
        self.shape = (len(PLAIN[KEPT - len(laid[0])]), len(PLAIN[KEPT - len(laid[1])]))
        self.acts: list[int] = []
        self.kids: list[int] = []
        self.points: list[int] = []
        self.pass_to = -1
        self.reset_to = -1
        self.leaf = None
        self.offset = -1

    def key(self):
        return (self.series, self.count, self.turn, self.last, self.said_go, self.laid, self.fresh)


def build(verbose=True):
    """The public tree down to four lays, with chance gathered and the go masks resolved."""
    weights = head_mod.joint()
    keeps = {tuple(k): i for i, k in enumerate(priors.keep_ranks())}

    nodes: list[Node] = []
    seen: dict = {}

    def visit(series, count, turn, last, said_go, laid):
        node = Node(series, count, turn, last, said_go, laid)
        key = node.key()
        if key in seen:
            return seen[key]
        index = len(nodes)
        seen[key] = index
        nodes.append(node)

        held = (KEPT - len(laid[0]), KEPT - len(laid[1]))
        # chance: each holding plus what that seat has laid names its keep
        rows = np.array([keeps.get(tuple(sorted(hand + laid[0])), -1) for hand in PLAIN[held[0]]])
        cols = np.array([keeps.get(tuple(sorted(hand + laid[1])), -1) for hand in PLAIN[held[1]]])
        block = weights[np.ix_(np.maximum(rows, 0), np.maximum(cols, 0))].copy()
        block[rows < 0, :] = 0.0
        block[:, cols < 0] = 0.0
        node.chance = block

        if node.depth == HEAD:
            node.leaf = (series, count, turn, last, said_go, held)
            return index

        node.can_act = playable_mask(held[turn], count)
        node.can_other = playable_mask(held[1 - turn], count)

        for rank in range(NUM_RANKS):
            total = count + tail.PIPS[rank]
            if total > tail.MAX_COUNT:
                continue
            after = list(laid)
            after[turn] = tuple(sorted(laid[turn] + (rank,)))
            if total == tail.MAX_COUNT:
                nxt = 1 - turn if KEPT - len(after[1 - turn]) else turn
                child = visit((), 0, nxt, -1, 0, (after[0], after[1]))
            else:
                child = visit(series + (rank,), total, 1 - turn, turn, said_go,
                              (after[0], after[1]))
            node.acts.append(rank)
            node.kids.append(child)
            node.points.append(tail.lay_points(series, rank))

        # this seat is stuck. A seat can only be stuck once the count passes twenty-one, since the
        # largest card is ten; below that every holding has something that fits.
        if count > tail.MAX_COUNT - max(tail.PIPS):
            # `said_go` already set means the other seat has passed, so it cannot play on and the
            # only continuation is the close. Offering a pass here would cycle: turn flips back and
            # forth between two nodes that both carry said_go.
            if not said_go:
                node.pass_to = visit(series, count, 1 - turn, last, 1, laid)
            nxt = 1 - last if last >= 0 and KEPT - len(laid[1 - last]) else max(last, turn)
            node.reset_to = visit((), 0, nxt, -1, 0, laid)
        node.award = (0.0 if node.last < 0 else
                      (tail.PER_GO if node.last == 0 else -tail.PER_GO))
        return index

    root = visit((), 0, PONE, -1, 0, ((), ()))
    if verbose:
        by_depth = np.bincount([n.depth for n in nodes], minlength=HEAD + 1)
        print(f'{len(nodes):,} nodes: ' + ', '.join(f'depth {d} {c:,}'
                                                    for d, c in enumerate(by_depth)), flush=True)
    return nodes, root


def leaves(nodes, verbose=True):
    """The plain sub-block of the variant-F table, one array per distinct leaf position."""
    values, offsets, keys, packed = table4.load()
    where = {tuple(key): index for index, key in enumerate(keys)}
    blocks: dict = {}
    started = time.perf_counter()
    for node in nodes:
        if node.leaf is None:
            continue
        row = where.get(node.leaf)
        if row is None:
            node.offset = -1
            continue
        node.offset = row
        if row in blocks:
            continue
        value = states.Value(*keys[row])
        mask = table4.unpack(value, packed[row])
        dense = np.zeros(value.shape(), dtype=np.float32)
        dense[mask] = values[int(offsets[row]):int(offsets[row + 1])]
        blocks[row] = dense[:node.shape[0], :node.shape[1]].astype(np.float64)
    if verbose:
        held = sum(b.nbytes for b in blocks.values())
        print(f'{len(blocks):,} leaf blocks, {held / 1e9:.2f} GB, '
              f'{time.perf_counter() - started:.0f}s', flush=True)
    return blocks


def legality(nodes):
    """`legal[holding, action]` per node -- whether the acting seat's holding contains that card."""
    for node in nodes:
        if node.leaf is not None:
            continue
        held = KEPT - len(node.laid[node.turn])
        legal = np.zeros((len(PLAIN[held]), len(node.acts)), dtype=bool)
        for slot, rank in enumerate(node.acts):
            legal[HOLDERS[held][rank], slot] = True
        node.legal = legal


def trained(nodes, verbose=True):
    """`solved+pegging` written out per node, for the end-to-end check."""
    started = time.perf_counter()
    out: dict[int, np.ndarray] = {}
    for index, node in enumerate(nodes):
        if node.leaf is not None:
            continue
        held = KEPT - len(node.laid[node.turn])
        opp_left = KEPT - len(node.laid[1 - node.turn])
        spread = np.zeros((len(PLAIN[held]), len(node.acts)))
        where = {rank: slot for slot, rank in enumerate(node.acts)}
        for row, hand in enumerate(PLAIN[held]):
            ranks, chances = baseline.action_weights(node.turn, hand, node.series, node.count,
                                                     opp_left, 0, node.said_go)
            for rank, chance in zip(ranks, chances):
                slot = where.get(rank)
                if slot is not None:
                    spread[row, slot] = chance
        out[index] = spread
    if verbose:
        print(f'frozen strategy for {len(out):,} nodes in {time.perf_counter() - started:.0f}s',
              flush=True)
    return out


def matching(regret, legal):
    """Positive regret in proportion, uniform over legal actions where there is none yet."""
    positive = np.where(legal, np.maximum(regret, 0.0), 0.0)
    total = positive.sum(axis=1, keepdims=True)
    flat = legal.astype(float)
    flat /= np.maximum(flat.sum(axis=1, keepdims=True), 1.0)
    return np.where(total > 0, positive / np.maximum(total, 1e-300), flat)


def descend(nodes, blocks, index, pi_p, pi_d, regret, total, fixed=None):
    """
    One node: recurse into every continuation, return `v[pone holding, dealer holding]`.

    `pi_p` and `pi_d` are each seat's own reach, per holding. Chance is held on the node and folded
    in only where a regret is written, which is what makes these counterfactual values rather than
    ordinary ones.
    """
    node = nodes[index]
    if node.leaf is not None:
        got = blocks.get(node.offset)
        return got if got is not None else np.zeros(node.shape)

    turn = node.turn
    held = KEPT - len(node.laid[turn])
    step = HOLDERS.get(held)                 # None once this seat has run out, which the tail does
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
        if node.pass_to >= 0:
            if turn == PONE:
                passed = descend(nodes, blocks, node.pass_to, pi_p * stuck,
                                 pi_d * node.can_other, regret, total, fixed)
            else:
                passed = descend(nodes, blocks, node.pass_to, pi_p * node.can_other,
                                 pi_d * stuck, regret, total, fixed)
        else:
            passed = None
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
        # counterfactual reach: chance times the *other* seat's own reach
        if turn == PONE:
            weight = node.chance * pi_d[None, :]
            for slot, rank in enumerate(node.acts):
                parents = step[rank]
                gap = values[slot] - out[parents, :]
                regret[index][parents, slot] += (weight[parents, :] * gap).sum(axis=1)
            total[index] += pi_p[:, None] * sigma
        else:
            weight = node.chance * pi_p[:, None]
            for slot, rank in enumerate(node.acts):
                parents = step[rank]
                # every value here is a differential to the *pone*. The dealer is maximising its own
                # side of it, so its regret is the negation -- without this the dealer plays to lose
                # and the iterate runs away from the game's value rather than toward it.
                gap = out[:, parents] - values[slot]
                regret[index][parents, slot] += (weight[:, parents] * gap).sum(axis=0)
            total[index] += pi_d[:, None] * sigma
    return out


def setup(verbose=True):
    nodes, root = build(verbose=verbose)
    legality(nodes)
    blocks = leaves(nodes, verbose=verbose)
    return nodes, root, blocks


def value(nodes, root, blocks, fixed):
    """The pegging differential to the pone per hand, when both seats play `fixed`."""
    node = nodes[root]
    got = descend(nodes, blocks, root, np.ones(node.shape[0]), np.ones(node.shape[1]),
                  None, None, fixed)
    return float((node.chance * got).sum())


def run(iterations=200, verbose=True):
    nodes, root, blocks = setup(verbose=verbose)
    regret = {i: np.zeros_like(n.legal, dtype=float) for i, n in enumerate(nodes)
              if n.leaf is None}
    total = {i: np.zeros_like(n.legal, dtype=float) for i, n in enumerate(nodes)
             if n.leaf is None}

    frozen = trained(nodes, verbose=verbose)
    base = value(nodes, root, blocks, frozen)
    if verbose:
        print(f'\nfrozen value to the pone {base:+.4f} '
              f'(gap.py measured {-1.1732:+.4f} on the 2-ply table)\n', flush=True)

    started = time.perf_counter()
    node = nodes[root]
    for step_no in range(iterations):
        got = descend(nodes, blocks, root, np.ones(node.shape[0]), np.ones(node.shape[1]),
                      regret, total)
        if verbose and ((step_no + 1) % 10 == 0 or step_no == 0):
            live = float((node.chance * got).sum())
            print(f'  {step_no + 1:>4} iterations {time.perf_counter() - started:>6.0f}s  '
                  f'value {live:+.4f}', flush=True)
    average = {i: matching(total[i], nodes[i].legal) for i in total}
    return nodes, root, blocks, average, base


class Solved:
    """
    A `head4` average strategy, in the shape `delta.sweep` asks a policy for.

    Keyed on the node rather than flattened per holding: 3,678 nodes against 1.7M information sets,
    with the per-holding mixture built on demand and remembered. `delta` calls this once per decision
    it walks, so rebuilding a dictionary each time would cost more than the walk.
    """

    def __init__(self, nodes, average):
        self.by_node = {}
        for index, sigma in average.items():
            node = nodes[index]
            self.by_node[(node.turn, node.series, node.count, node.last, node.said_go,
                          node.laid)] = (sigma, tuple(node.acts))
        self.seen: dict = {}

    def get(self, key):
        turn, hand, series, count, last, said_go, laid = key
        got = self.seen.get(key)
        if got is not None:
            return got
        found = self.by_node.get((turn, series, count, last, said_go, laid))
        if found is None:
            return None
        sigma, acts = found
        row = WHERE[len(hand)][hand]
        live = [(rank, sigma[row, slot]) for slot, rank in enumerate(acts) if sigma[row, slot] > 0]
        got = (tuple(r for r, _ in live), tuple(w for _, w in live))
        self.seen[key] = got
        return got


def respond(nodes, blocks, index, seat, pi_p, pi_d, fixed):
    """
    `seat`'s best response against `fixed`, returned as `v[pone holding, dealer holding]`.

    At the responder's own nodes the action is chosen per holding, on the value *aggregated over the
    opponent's holdings* -- a best response answers an information set, not a cell, and picking per
    cell would be reading the opponent's cards. The weights are the counterfactual reach, chance
    times the opponent's own reach, which is what makes the choice the one a real player faces.
    """
    node = nodes[index]
    if node.leaf is not None:
        got = blocks.get(node.offset)
        return got if got is not None else np.zeros(node.shape)

    turn = node.turn
    held = KEPT - len(node.laid[turn])
    step = HOLDERS.get(held)
    sigma = fixed[index]

    values = []
    for slot, rank in enumerate(node.acts):
        parents = step[rank]
        share = sigma[parents, slot]
        if turn == PONE:
            child = respond(nodes, blocks, node.kids[slot], seat,
                            pi_p[parents] * (1.0 if turn == seat else share), pi_d, fixed)
        else:
            child = respond(nodes, blocks, node.kids[slot], seat, pi_p,
                            pi_d[parents] * (1.0 if turn == seat else share), fixed)
        signed = node.points[slot] if turn == PONE else -node.points[slot]
        values.append(child + signed)

    out = np.zeros(node.shape)
    if turn == seat and node.acts:
        # score every action against the belief, then commit to one per holding. A seat with no
        # cards has nothing to score -- the stuck blend below is the whole value there.
        rows = len(PLAIN[held])
        score = np.full((rows, len(node.acts)), -np.inf)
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


def exploitability(nodes, root, blocks, fixed):
    """
    `(pone gain, dealer gain, value)` in pegging points a hand.

    Zero sum, so at equilibrium the two gains cancel and their sum is zero. Anything above zero is
    what is still on the table, which needs no reference value to read.
    """
    node = nodes[root]
    ones = (np.ones(node.shape[0]), np.ones(node.shape[1]))
    live = float((node.chance * descend(nodes, blocks, root, *ones, None, None, fixed)).sum())
    best_pone = float((node.chance * respond(nodes, blocks, root, PONE, *ones, fixed)).sum())
    best_dealer = float((node.chance * respond(nodes, blocks, root, DEALER, *ones, fixed)).sum())
    return best_pone - live, live - best_dealer, live


def build_tail(start, reach):
    """
    The subgame from one depth-4 position to the end of the hand, plies 5-8.

    `reach` is the arrival distribution over `(pone holding, dealer holding)` -- chance and both
    seats' head play, folded together. Inside the subgame it *is* the chance node, and it propagates
    to children by the same holder gather the values use.

    This is unsafe subgame solving in the usual sense: the belief is taken as given, so a best
    response here is measured against an opponent that played the head as modelled rather than one
    free to have steered the belief. That is the right question for "what would a live tail solve
    win against this opponent", and the wrong one for a bound on a fully rational adversary.
    """
    nodes: list[Node] = []
    seen: dict = {}
    blocks: dict = {}

    def visit(series, count, turn, last, said_go, laid, chance, fresh=0):
        node = Node(series, count, turn, last, said_go, laid, fresh)
        key = node.key()
        if key in seen:
            return seen[key]
        index = len(nodes)
        seen[key] = index
        nodes.append(node)
        node.chance = chance
        held = (KEPT - len(laid[0]), KEPT - len(laid[1]))
        award = 0.0 if last < 0 else (tail.PER_GO if last == 0 else -tail.PER_GO)
        node.award = award

        if held[0] == 0 and held[1] == 0:
            node.leaf = 'terminal'
            node.offset = index
            blocks[index] = np.full((1, 1), award)          # last card
            return index

        node.can_act = playable_mask(held[turn], count)
        node.can_other = playable_mask(held[1 - turn], count)

        down = Counter(laid[0]) + Counter(laid[1])
        for rank in range(NUM_RANKS):
            total = count + tail.PIPS[rank]
            if total > tail.MAX_COUNT or held[turn] == 0:
                continue
            if down[rank] >= 4:
                continue          # the deck holds four; the head window can never reach this
            after = list(laid)
            after[turn] = tuple(sorted(laid[turn] + (rank,)))
            spread = HOLDERS[held[turn]][rank]
            below = chance[spread, :] if turn == PONE else chance[:, spread]
            if not below.any():
                continue          # no deal that reaches here can play this card
            if total == tail.MAX_COUNT:
                nxt = 1 - turn if KEPT - len(after[1 - turn]) else turn
                child = visit((), 0, nxt, -1, 0, (after[0], after[1]), below)
            else:
                child = visit(series + (rank,), total, 1 - turn, turn, said_go,
                              (after[0], after[1]), below)          # a lay clears `fresh`
            node.acts.append(rank)
            node.kids.append(child)
            node.points.append(tail.lay_points(series, rank))

        # a seat with no cards is stuck at any count, so the guard is not just the count here
        if held[turn] == 0 or count > tail.MAX_COUNT - max(tail.PIPS):
            if not fresh:
                node.pass_to = visit(series, count, 1 - turn, last, 1, laid, chance, 1)
            # exactly `tail.expected`'s rule: the go passes to the other seat if it still holds
            # cards, and otherwise stays with whoever laid last. The head window could not reach a
            # seat with an empty hand, so this only bites here.
            if last < 0:
                nxt = turn if held[turn] else 1 - turn
            else:
                nxt = 1 - last if KEPT - len(laid[1 - last]) else last
            node.reset_to = visit((), 0, nxt, -1, 0, laid, chance)
        return index

    root = visit(*start, reach)
    legality(nodes)
    return nodes, root, blocks


def arrivals(nodes, root, blocks, fixed):
    """
    `{depth-4 node index: arrival matrix}` under `fixed` -- chance times both seats' head reach.

    A plain forward walk: no values are needed, so nothing comes back up.
    """
    out: dict = {}

    def forward(index, pi_p, pi_d):
        node = nodes[index]
        if node.leaf is not None:
            got = out.get(index)
            block = node.chance * pi_p[:, None] * pi_d[None, :]
            out[index] = block if got is None else got + block
            return
        turn = node.turn
        held = KEPT - len(node.laid[turn])
        sigma = fixed[index]
        for slot, rank in enumerate(node.acts):
            parents = HOLDERS[held][rank]
            share = sigma[parents, slot]
            if turn == PONE:
                forward(node.kids[slot], pi_p[parents] * share, pi_d)
            else:
                forward(node.kids[slot], pi_p, pi_d[parents] * share)
        stuck = ~node.can_act
        if stuck.any():
            if node.pass_to >= 0:
                forward(node.pass_to,
                        pi_p * (stuck if turn == PONE else node.can_other),
                        pi_d * (node.can_other if turn == PONE else stuck))
            forward(node.reset_to,
                    pi_p * (stuck if turn == PONE else ~node.can_other),
                    pi_d * (~node.can_other if turn == PONE else stuck))

    node = nodes[root]
    forward(root, np.ones(node.shape[0]), np.ones(node.shape[1]))
    return out


def solve_tail(sub, sroot, sblocks, iterations=100):
    """CFR on one tail subgame. Returns the average strategy, which is what converges."""
    regret = {i: np.zeros_like(n.legal, dtype=float) for i, n in enumerate(sub) if n.leaf is None}
    total = {i: np.zeros_like(n.legal, dtype=float) for i, n in enumerate(sub) if n.leaf is None}
    node = sub[sroot]
    ones = (np.ones(node.shape[0]), np.ones(node.shape[1]))
    for _ in range(iterations):
        descend(sub, sblocks, sroot, *ones, regret, total)
    return {i: matching(total[i], sub[i].legal) for i in total}

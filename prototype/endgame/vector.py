"""
Vector-form CFR at 120-120.

`equilibrium.py` samples one pair of holdings per iteration and updates the handful of information
sets on that path. Measured, it touched 769,985 of 960,330 sets after 600,000 iterations — roughly
one visit each — so it was undersampled rather than slowly converging, and the gap fell like
`N^-0.19` where CFR should give `N^-0.5`.

This walks the **public** tree instead. A history is public, so every holding consistent with it
sits at the same node, and one traversal updates *every* information set. The chance node is
enumerated rather than sampled.

**The private state is a count matrix, and that is what makes it fast in Python.** Each player's
possible holdings are one `(states, 13)` array of how many of each rank they still hold. Legality,
action masking and playing a card are then array operations over every holding at once — no loop
over states anywhere, which is what killed the obvious implementation.

Two things are approximated, both stated rather than buried:

  * **the chance node is factorised.** The two holdings are not independent — a card in one hand is
    not in the other — but carrying the joint would mean a `1820 x 1820` matrix at every node.
    Blocking is applied to the marginals instead, so the correlation between the two hands is lost;
  * **branches below a reach threshold are pruned.** The mass is dropped, not misassigned, and
    `pruned` reports how much, so the error is measured rather than assumed.
"""
from __future__ import annotations

import time

import numpy as np

from prototype.endgame import priors, solve
from prototype.endgame.game import PIPS, lay_points
from version_4.src.rules.pegging import MAX_COUNT
from version_4.src.rules.seats import Seat

NUM_RANKS = 13
PONE, DEALER = 0, 1

#: pip values as a row, so legality is one comparison
PIP_ROW = np.array(PIPS)

#: a branch carrying less reach than this is dropped. The pruned mass is reported.
FLOOR = 1e-7


def holdings():
    """`(counts, priors)` — every keep as a rank-count row, and how often each seat holds it."""
    ranks = priors.keep_ranks()
    counts = np.zeros((len(ranks), NUM_RANKS), dtype=np.int8)
    for index, keep in enumerate(ranks):
        for rank in keep:
            counts[index, rank] += 1
    marginal = priors.marginal().sum(axis=2)          # over the flush bit, which is inert here
    return counts, marginal / marginal.sum(axis=1, keepdims=True)


class Tree:
    """Regrets and strategy sums, one array per public node, indexed by holding within it."""

    def __init__(self):
        self.regret: dict = {}
        self.total: dict = {}
        self.pruned = 0.0

    def strategy(self, key, legal):
        """Regret matching over a `(states, 13)` legality mask, uniform where regret is absent."""
        regret = self.regret.get(key)
        if regret is None:
            regret = self.regret[key] = np.zeros(legal.shape, dtype=np.float32)
        positive = np.where(legal, np.maximum(regret, 0.0), 0.0)
        total = positive.sum(axis=1, keepdims=True)
        spread = np.where(total > 0, positive / np.maximum(total, 1e-300),
                          legal / np.maximum(legal.sum(axis=1, keepdims=True), 1))
        return spread


def descend(tree, series, count, turn, mine, my_reach, my_prior, theirs, their_reach, me,
            floor=FLOOR):
    """
    Expected value for `me`, as a vector over `me`'s holdings that are still possible here.

    **The state set shrinks with the history**, and it has to. A holding is only consistent with a
    node if it still contains the cards its owner has laid, so by the seventh card thirteen holdings
    remain of eighteen hundred. Carrying all of them everywhere is what made the first attempt run
    out of memory: the regret array at a node is `(holdings, 13)`, and the count is what makes it
    affordable. The shrinking is driven by the *history*, not by reach, so the state set at a node
    is the same on every iteration and its regrets stay addressable.
    """
    acting = mine if turn == me else theirs

    # a deck holds four of each rank, and the series is public — without this the factorised chance
    # would let both players lay the same card, and the scorer would be asked to rank a five-card
    # pair that cannot exist
    used = np.bincount(np.asarray(series, dtype=np.int64), minlength=NUM_RANKS)
    room = (count + PIP_ROW <= MAX_COUNT) & (used < 4)
    legal = (acting > 0) & room
    stuck = ~legal.any(axis=1)

    key = (series, turn)
    spread = tree.strategy(key, legal)

    if turn == me:
        per_action = np.zeros(legal.shape, dtype=np.float32)
        for rank in range(NUM_RANKS):
            live = legal[:, rank]
            if not live.any():
                continue
            if lay_points(series, rank):
                per_action[live, rank] = 1.0     # scoring ends it, and `me` scored
                continue
            child = mine[live].copy()
            child[:, rank] -= 1
            got = descend(tree, series + (rank,), count + PIPS[rank], 1 - turn,
                          child, (my_reach * spread[:, rank])[live], my_prior[live],
                          theirs, their_reach, me, floor)
            per_action[live, rank] = got
        value = (spread * per_action).sum(axis=1)
        value[stuck] = 0.0                       # cannot lay: the opponent takes the go
        weight = my_prior * float(their_reach.sum())
        tree.regret[key] += weight[:, None] * np.where(legal, per_action - value[:, None], 0.0)
        running = tree.total.get(key)
        if running is None:
            running = tree.total[key] = np.zeros(legal.shape, dtype=np.float32)
        running += (my_reach[:, None] * spread).astype(np.float32)
        return value

    # the opponent acts: average over what they do, weighted by how likely each is to be here
    total = float(their_reach.sum())
    if total <= 0.0:
        return np.zeros(len(mine), dtype=np.float32)
    value = np.zeros(len(mine), dtype=np.float32)
    conceded = float(their_reach[stuck].sum())
    if conceded > 0.0:
        value += conceded / total                # they cannot lay, so `me` takes the go
    for rank in range(NUM_RANKS):
        live = legal[:, rank]
        if not live.any():
            continue
        mass = float((their_reach * spread[:, rank])[live].sum())
        if mass <= floor * total:
            tree.pruned += mass
            continue
        if lay_points(series, rank):
            continue                             # they score, and `me` gets nothing
        child = theirs[live].copy()
        child[:, rank] -= 1
        got = descend(tree, series + (rank,), count + PIPS[rank], 1 - turn,
                      mine, my_reach, my_prior,
                      child, (their_reach * spread[:, rank])[live], me, floor)
        value += (mass / total) * got
    return value


def iterate(tree, counts, priors_, floor=FLOOR):
    """One pass per player: every information set updated, every holding enumerated."""
    for me in (PONE, DEALER):
        descend(tree, (), 0, PONE, counts.copy(), priors_[me].astype(np.float32),
                priors_[me].astype(np.float32), counts.copy(),
                priors_[1 - me].astype(np.float32), me, floor)


def average(tree):
    """A `solve.walk`-shaped opponent backed by the average strategy."""
    from prototype.endgame import baseline
    from prototype.endgame.game import legal as legal_ranks

    ranks = priors.keep_ranks()
    index = {keep: i for i, keep in enumerate(ranks)}

    def act(seat, hand, series, count, opp_left, flush):
        options = legal_ranks(tuple(hand), count)
        if len(options) <= 1:
            return options, np.ones(len(options))
        running = tree.total.get((tuple(series), seat))
        if running is None:
            return baseline.action_weights(seat, hand, series, count, opp_left, flush)
        row = np.zeros(NUM_RANKS)
        for rank in options:
            row[rank] = running[:, rank].sum()
        if row.sum() <= 0:
            return baseline.action_weights(seat, hand, series, count, opp_left, flush)
        row = row[list(options)]
        return options, row / row.sum()
    return act


def gap(tree, sample=200, seed=1):
    """`BR(pone) + BR(dealer) - 1`, deal-weighted — zero exactly at equilibrium."""
    act = average(tree)
    ranks = priors.keep_ranks()
    marginal = priors.marginal().sum(axis=2)
    total = 0.0
    for slot, other in ((PONE, Seat.DEALER), (DEALER, Seat.PONE)):
        weight = marginal[slot] / marginal[slot].sum()
        picks = np.argsort(-weight)[:sample]
        share = weight[picks] / weight[picks].sum()
        values = [solve.walk(slot, ranks[k], 0, priors.belief(ranks[k], other),
                             optimise=True, against=act) for k in picks]
        total += float(share @ np.array(values))
    return total - 1.0


def run(iterations=40, checkpoints=(), verbose=True):
    counts, priors_ = holdings()
    tree = Tree()
    history = []
    started = time.perf_counter()
    for step in range(iterations):
        iterate(tree, counts, priors_)
        if step + 1 in checkpoints:
            measured = gap(tree)
            history.append((step + 1, measured, time.perf_counter() - started))
            if verbose:
                print(f'  {step + 1:>4} iterations  {time.perf_counter() - started:>6.0f}s  '
                      f'nodes {len(tree.regret):>8,}  pruned {tree.pruned:.2e}  '
                      f'gap {measured:+.4f}', flush=True)
    return tree, history

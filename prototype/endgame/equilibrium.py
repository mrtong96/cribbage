"""
The equilibrium at 120-120, and how far `solved+pegging` sits from it.

`solve.walk` answers "how much can a perfect opponent-aware player take off *this* opponent" — an
exploitability, and an upper bound on what a symmetric improvement is worth, because a real opponent
would stop playing into it. This answers the other question: what both players converge to when
neither is a fixed target.

**External-sampling MCCFR**, chosen for fitting the shape of the problem rather than for being
fashionable. The chance node is a pair of holdings drawn from stage 1's discard priors; sampling it
costs one draw per iteration while enumerating it would cost 3.3M. The play tree beneath a sampled
pair is tiny — the hand ends at the first point — so a traversal is cheap and the iteration count
can be large.

**The information set is the trained table's own key**, `(seat, hand, tail, count, opp_left,
flush)`. That is an abstraction: it keeps the last `PILE_TAIL` cards of the series and forgets what
came before, so a player cannot use the whole history to infer what is gone. It is used here
deliberately, because the equilibrium is being compared against a policy that plays in exactly that
abstraction — measuring one in a richer space than the other would flatter whichever got the
richer one. Reachable sets: **960,330**, against 18.4M if the full history were kept.

**The optimality gap is a sum, not a difference.** In a zero-sum game one of the two players takes
the first point, so at equilibrium the two best-response values sum to exactly one. Anything above
one is exploitability, shared between the seats, and it needs no reference value to interpret.
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from prototype.endgame import baseline, priors, solve
from prototype.endgame.game import PIPS, legal, lay_points, without
from version_4.src.pegging import kernel
from version_4.src.rules.seats import Seat

PONE, DEALER = 0, 1


def joint(seed: int = 0, floor: float = 1e-9):
    """
    `(pone keeps, dealer keeps, weights)` — the deal, as a distribution over pairs of holdings.

    The two are not independent: a card in one hand is not in the other. `availability` grades that
    the same way `priors.belief` does, which keeps this consistent with the belief the solver
    carries.
    """
    from version_4.src.pegging.exploit import availability

    ranks = priors.keep_ranks()
    marginal = priors.marginal()
    pairs, weights = [], []
    for i, mine in enumerate(ranks):
        share_p = marginal[PONE][i].sum()
        if share_p <= floor:
            continue
        for j, theirs in enumerate(ranks):
            share_d = marginal[DEALER][j].sum()
            if share_d <= floor:
                continue
            room = availability(mine, theirs, 4)
            if room <= 0.0:
                continue
            pairs.append((i, j))
            weights.append(share_p * share_d * room)
    weights = np.array(weights)
    return np.array(pairs), weights / weights.sum()


class Learned:
    """A strategy over the trained table's information sets, learned by regret matching."""

    def __init__(self):
        self.regret: dict = defaultdict(lambda: None)
        self.total: dict = defaultdict(lambda: None)

    @staticmethod
    def key(seat, hand, series, count, opp_left, flush):
        return (seat, tuple(hand), tuple(series[-kernel.PILE_TAIL:]), count, opp_left, flush)

    def strategy(self, key, size):
        """
        Regret matching: positive regret in proportion, uniform where there is none yet.

        Plain lists, not arrays. Every vector here is at most four long, and numpy's per-call
        overhead on a four-element array is several times the arithmetic — measured at 404
        iterations a second with arrays against 1,500 without.
        """
        regret = self.regret[key]
        if regret is None:
            regret = self.regret[key] = [0.0] * size
        total = 0.0
        for value in regret:
            if value > 0.0:
                total += value
        if total <= 0.0:
            share = 1.0 / size
            return [share] * size
        return [value / total if value > 0.0 else 0.0 for value in regret]

    def accumulate(self, key, spread):
        running = self.total[key]
        if running is None:
            running = self.total[key] = [0.0] * len(spread)
        for index, value in enumerate(spread):
            running[index] += value

    def average(self):
        """The average strategy, which is what converges — the current one does not."""
        out = {}
        for key, running in self.total.items():
            total = sum(running)
            out[key] = ([value / total for value in running] if total > 0
                        else [1.0 / len(running)] * len(running))
        return out

    def policy(self, table=None):
        """A `solve.walk`-shaped opponent, backed by the average strategy."""
        table = self.average() if table is None else table

        def act(seat, hand, series, count, opp_left, flush):
            options = legal(tuple(hand), count)
            if len(options) <= 1:
                return options, np.ones(len(options))
            spread = table.get(self.key(seat, hand, series, count, opp_left, flush))
            if spread is None:
                return baseline.action_weights(seat, hand, series, count, opp_left, flush)
            return options, spread
        return act


def traverse(learned, hands, flush, series, count, turn, traverser, rng):
    """
    One external-sampling pass: the traverser tries everything, the opponent is sampled.

    Returns the traverser's chance of taking the first point from here.
    """
    options = legal(hands[turn], count)
    if not options:
        return 1.0 if turn != traverser else 0.0      # cannot lay: the other takes the go

    if len(options) == 1:
        rank = options[0]
        if lay_points(series, rank):
            return 1.0 if turn == traverser else 0.0
        nxt = list(hands)
        nxt[turn] = without(hands[turn], rank)
        return traverse(learned, tuple(nxt), flush, series + (rank,), count + PIPS[rank],
                        1 - turn, traverser, rng)

    key = learned.key(turn, hands[turn], series, count, len(hands[1 - turn]), flush[turn])
    spread = learned.strategy(key, len(options))

    def after(rank):
        if lay_points(series, rank):
            return 1.0 if turn == traverser else 0.0
        nxt = list(hands)
        nxt[turn] = without(hands[turn], rank)
        return traverse(learned, tuple(nxt), flush, series + (rank,), count + PIPS[rank],
                        1 - turn, traverser, rng)

    if turn != traverser:
        learned.accumulate(key, spread)
        draw = rng.random()
        running = 0.0
        picked = options[-1]
        for index, chance in enumerate(spread):
            running += chance
            if draw <= running:
                picked = options[index]
                break
        return after(picked)

    values = [after(rank) for rank in options]
    value = 0.0
    for chance, got in zip(spread, values):
        value += chance * got
    regret = learned.regret[key]
    for index, got in enumerate(values):
        regret[index] += got - value
    return value


def run(iterations=200_000, seed=0, checkpoints=(), verbose=True):
    """Iterate, and report the optimality gap at each checkpoint."""
    pairs, weights = joint()
    ranks = priors.keep_ranks()
    rng = np.random.default_rng(seed)
    learned = Learned()
    history = []
    started = time.perf_counter()

    draws = rng.choice(len(pairs), size=iterations, p=weights)
    for step in range(iterations):
        i, j = pairs[draws[step]]
        hands = (ranks[i], ranks[j])
        for traverser in (PONE, DEALER):
            traverse(learned, hands, (0, 0), (), 0, PONE, traverser, rng)
        if step + 1 in checkpoints:
            gap = optimality_gap(learned)
            history.append((step + 1, gap, time.perf_counter() - started))
            if verbose:
                print(f'  {step + 1:>9,} iterations  {time.perf_counter() - started:>6.0f}s  '
                      f'info sets {len(learned.regret):>8,}  gap {gap:+.4f}', flush=True)
    return learned, history


def optimality_gap(learned, sample=240, seed=1):
    """
    How much both seats together could still take by deviating.

    At equilibrium exactly one player takes the first point, so the two best-response values sum to
    one. The excess is what is still on the table, and it needs no reference number to read.
    """
    act = learned.policy()
    rng = np.random.default_rng(seed)
    ranks = priors.keep_ranks()
    picks = rng.choice(len(ranks), size=sample, replace=False)
    total = 0.0
    for seat, other in ((PONE, Seat.DEALER), (DEALER, Seat.PONE)):
        values = [solve.walk(seat, ranks[k], 0, priors.belief(ranks[k], other),
                             optimise=True, against=act) for k in picks]
        total += float(np.mean(values))
    return total - 1.0

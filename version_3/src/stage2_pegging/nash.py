"""
Equilibrium-seeking on the pegging strategy itself (DESIGN.md §6.9 — milestone 12 prototype).

Two hypotheses, and this module exists to separate them.

§6.8.5 measured the champion's residual at δ₂ ≈ 0.65 and showed more episodes will not move it.
§11.1.3 then found that residual sitting at the **opening** of the hand, on information sets with
thousands of visits each — the best-sampled part of the table, not the worst. The natural reading
was that this is the information set's fault: a key that drops the play history cannot know what
the opponent's lead implied, and no amount of data fixes that.

The competing reading is that it is the **parameterization's** fault. The table plays
`p(a) = softmax(τ · Q(a))`, which is a one-dimensional curve through the simplex: the only mixed
strategies it can express are those ordered by Q and spaced by a single global sharpness that
was set to 1.0 and never tuned (§6.8.4). A Nash equilibrium of this game is a mixed strategy
chosen freely at each information set, and there is no reason for it to lie on that curve.

`WeightPolicy` decouples them. Each information set gets its **own free weight vector**, warm
started so that `softmax(τ · w)` reproduces exactly what the table already played — the inverse
of a softmax is a logarithm, so `w = log π / τ` costs nothing and changes nothing on the first
step. From there `w` moves by gradient ascent on the exact advantages the best-response search
already computes, and Q is no longer consulted at those nodes.

**`WeightPolicy` ascends, and ascent is not equilibrium-seeking** (§6.9.1). Its update only ever
says "move toward the best response here", so its fixed point is an iterated-best-response fixed
point. `RegretMatchingPolicy` below is the CFR-style alternative, whose *average* iterate is the
one with a convergence argument behind it.

**The counts field is left alone**, deliberately. It carries the prior's strength (§6.4) *and*
§12.3's evidence signal, and a strategy updater has no business rewriting either as a side
effect. The consequence is a known inconsistency — `support` describes the softmax the table
would play, not the weights this serves. Reconciling them, and freezing these keys against
further Monte-Carlo updates so the two do not fight, is §6.9's open question.

**This can cycle, and that is the thing to watch.** Ascending the advantage makes the policy
more predictable, and δ₂ is measured against an opponent that re-best-responds every iteration,
so it punishes predictability directly. Averaging the iterates is the standard remedy; the
harness reports both the current and the averaged strategy so the difference is visible rather
than assumed.
"""
from dataclasses import dataclass, field

import numpy as np

from version_3.src.core import cards
from version_3.src.core.seats import SEATS
from version_3.src.stage2_pegging import best_response as br
# module level, not an attribute: a `FlatAccumulator` is pickled to workers with the policy that
# wraps it, and a stored module reference makes that fail with `cannot pickle 'module' object`
from version_3.src.stage2_pegging import fast as fast_module
from version_3.src.stage2_pegging.policy import InfoKey, decode_key, encode_key

NUM_RANKS = cards.NUM_RANKS

#: how many of our own cards to touch. §11.1.3 measured 82% of the dealer's δ₂ and 81% of the
#: non-dealer's in the first two cards, on keys with thousands of visits; the third card is 46%
#: singletons and worth 0.18 a decision. Two is where the evidence and the error coincide.
DEFAULT_DEPTH = 2

#: real visits a key needs before its strategy is taken off the table's softmax. `None` accepts
#: every key.
#:
#: The filter was there for gradient ascent, whose step is scaled by the table's own mixture and
#: so is only as good as the counts behind it. Regret matching does not read the table at all —
#: its numbers are exact best-response values from the search — so a thin key is no less
#: trustworthy than a thick one, and excluding it just leaves part of the opening unsolved.
DEFAULT_MIN_VISITS = None

#: belief pruning for collection. `None` keeps every entry the measurement path keeps.
#:
#: A looser threshold is available and measured — 2e-3 is 2.9x faster with a gradient still
#: 0.989 cosine aligned (§10.8) — but it is **not** the default. Throughput is not the lever
#: this prototype is exploring: the open question is which update rule reaches the opening
#: equilibrium, and an approximation that biases δ₂ by +0.06 makes every comparison between
#: rules harder to read for a speedup that does not change which rule wins. Pass it explicitly
#: when a sweep is long enough to need it.
DEFAULT_COLLECT_PRUNE = None


@dataclass
class Accumulator:
    """
    What one best-response pass says about our early decisions.

    Everything is reach-weighted: a node reached one hand in a thousand should move a running
    average by a thousandth. Rank-indexed rather than indexed by position in `legal`, because
    two different counts reach the same key with different legal sets and a positional array
    would silently mix them.
    """
    gradient: dict = field(default_factory=dict)   # d/dw of expected value under softmax
    regret: dict = field(default_factory=dict)     # advantage, for regret matching
    strategy: dict = field(default_factory=dict)   # reach-weighted policy played
    best: dict = field(default_factory=dict)       # reach-weighted best response
    reach: dict = field(default_factory=dict)      # how often we get here at all
    collected: float = 0.0                         # reach-weighted local regret seen

    def __len__(self) -> int:
        return len(self.gradient)

    def _rows(self, key: InfoKey):
        row = self.gradient.get(key)
        if row is None:
            self.gradient[key] = np.zeros(NUM_RANKS)
            self.regret[key] = np.zeros(NUM_RANKS)
            self.strategy[key] = np.zeros(NUM_RANKS)
            self.best[key] = np.zeros(NUM_RANKS)
            self.reach[key] = 0.0
        return (self.gradient[key], self.regret[key], self.strategy[key], self.best[key])

    def observe(self, key: InfoKey, legal, values: np.ndarray, weights: np.ndarray,
                reach: float, local: float) -> None:
        """
        Record one decision node.

        `values[i]` is the value of playing `legal[i]` and best-responding thereafter, and
        `weights` is what the policy actually plays. The advantage is their difference from the
        policy's own mean, so it is zero-mean under `weights` by construction.

        The gradient is the softmax policy gradient: with `p = softmax(τ·w)` and objective
        `Σ_a p(a) V(a)`, `∂/∂w_a = τ · p(a) · advantage(a)`, and τ folds into the step size.
        Note it is *not* the same direction as regret matching — it is damped by `p(a)`, so an
        action the policy already avoids moves slowly rather than jumping, which is what keeps a
        single step from collapsing the mixture onto the argmax.
        """
        gradient, regret, strategy, best = self._rows(key)
        advantage = values - float(weights @ values)
        for index, rank in enumerate(legal):
            gradient[rank] += reach * weights[index] * advantage[index]
            regret[rank] += reach * advantage[index]
            strategy[rank] += reach * weights[index]
        best[legal[int(np.argmax(values))]] += reach
        self.reach[key] += reach
        self.collected += reach * local

    def merge(self, other) -> None:
        for key in other.gradient:
            self._rows(key)
            for name in ('gradient', 'regret', 'strategy', 'best'):
                getattr(self, name)[key] += getattr(other, name)[key]
            self.reach[key] += other.reach[key]
        self.collected += other.collected

    # ---- the read interface `RegretMatchingPolicy` and the reporters use, shared with
    # `FlatAccumulator` so neither of them knows which storage it is talking to

    def mass_for(self, key: InfoKey, legal, which: str):
        row = getattr(self, which).get(key)
        return None if row is None else row[list(legal)]

    def rows(self, which: str):
        """`(key, row over legal actions, legal)` for every information set held."""
        source = getattr(self, which)
        for key in source:
            legal = br.legal_plays(key.own_ranks, key.count)
            if legal:
                yield key, source[key][list(legal)], legal

    def weight_of(self, key: InfoKey) -> float:
        return self.reach.get(key, 0.0)



class FlatAccumulator:
    """
    The same four accumulators as `Accumulator`, in packed arrays instead of dicts.

    At six plies the window is 7.4M information sets (§6.9.3), which as
    `dict[InfoKey -> ndarray(13)]` is about 9.7 GB — most of it Python object overhead and
    thirteen rank columns of which at most four can ever be legal. §6.9's compaction argument
    applies unchanged: `own_ranks` is in the key, so the rank-to-column map is a pure function of
    the key and four columns suffice. With float32 that is **76 bytes a slot** against roughly
    1,300, and the same window fits in about 1.3 GB.

    Open-addressed on the packed int64 key, reusing `fast`'s probe and column kernels rather than
    growing a second implementation of either.
    """

    #: at most four ranks can be legal from any information set
    COLUMNS = 4

    def __init__(self, capacity: int = 1 << 20):
        self.capacity = int(capacity)
        self.keys = np.zeros(self.capacity, dtype=np.int64)
        self.gradient = np.zeros((self.capacity, self.COLUMNS), dtype=np.float32)
        self.regret = np.zeros((self.capacity, self.COLUMNS), dtype=np.float32)
        self.strategy = np.zeros((self.capacity, self.COLUMNS), dtype=np.float32)
        self.best = np.zeros((self.capacity, self.COLUMNS), dtype=np.float32)
        self.reach = np.zeros(self.capacity, dtype=np.float64)
        self.used = np.zeros(1, dtype=np.int64)
        self.collected = 0.0

    def __len__(self) -> int:
        return int(self.used[0])

    def nbytes(self) -> int:
        return (self.keys.nbytes + self.gradient.nbytes + self.regret.nbytes
                + self.strategy.nbytes + self.best.nbytes + self.reach.nbytes)

    @property
    def mask(self) -> np.int64:
        return np.int64(self.capacity - 1)

    def _slot(self, packed: int, insert: bool) -> int:
        index, found = fast_module._probe(self.keys, np.int64(packed), self.mask)
        if found:
            return int(index)
        if not insert:
            return -1
        if (self.used[0] + 1) * 2 > self.capacity:
            self._grow()
            index, _ = fast_module._probe(self.keys, np.int64(packed), self.mask)
        self.keys[index] = packed
        self.used[0] += 1
        return int(index)

    def _grow(self) -> None:
        old = (self.keys, self.gradient, self.regret, self.strategy, self.best, self.reach)
        self.capacity *= 2
        self.keys = np.zeros(self.capacity, dtype=np.int64)
        for name in ('gradient', 'regret', 'strategy', 'best'):
            setattr(self, name, np.zeros((self.capacity, self.COLUMNS), dtype=np.float32))
        self.reach = np.zeros(self.capacity, dtype=np.float64)
        for source in np.flatnonzero(old[0]):
            index, _ = fast_module._probe(self.keys, old[0][source], self.mask)
            self.keys[index] = old[0][source]
            self.gradient[index] = old[1][source]
            self.regret[index] = old[2][source]
            self.strategy[index] = old[3][source]
            self.best[index] = old[4][source]
            self.reach[index] = old[5][source]

    def observe(self, key: InfoKey, legal, values: np.ndarray, weights: np.ndarray,
                reach: float, local: float) -> None:
        packed = encode_key(key) + 1
        slot = self._slot(packed, insert=True)
        advantage = values - float(weights @ values)
        for index, rank in enumerate(legal):
            column = fast_module._column_of(packed, int(rank))
            self.gradient[slot, column] += reach * weights[index] * advantage[index]
            self.regret[slot, column] += reach * advantage[index]
            self.strategy[slot, column] += reach * weights[index]
        self.best[slot, fast_module._column_of(packed, int(legal[int(np.argmax(values))]))] += reach
        self.reach[slot] += reach
        self.collected += reach * local

    def merge(self, other) -> None:
        if isinstance(other, FlatAccumulator):
            for source in np.flatnonzero(other.keys):
                slot = self._slot(int(other.keys[source]), insert=True)
                for name in ('gradient', 'regret', 'strategy', 'best'):
                    getattr(self, name)[slot] += getattr(other, name)[source]
                self.reach[slot] += other.reach[source]
        else:                                   # pooling a dict pass into packed storage
            for key in other.gradient:
                packed = encode_key(key) + 1
                slot = self._slot(packed, insert=True)
                for rank in range(NUM_RANKS):
                    column = fast_module._column_of(packed, rank)
                    if column < 0:
                        continue
                    for name in ('gradient', 'regret', 'strategy', 'best'):
                        getattr(self, name)[slot, column] += getattr(other, name)[key][rank]
                self.reach[slot] += other.reach[key]
        self.collected += other.collected

    def mass_for(self, key: InfoKey, legal, which: str):
        packed = encode_key(key) + 1
        slot = self._slot(packed, insert=False)
        if slot < 0:
            return None
        source = getattr(self, which)
        return np.array([source[slot, fast_module._column_of(packed, int(rank))]
                         for rank in legal], dtype=np.float64)

    def weight_of(self, key: InfoKey) -> float:
        slot = self._slot(encode_key(key) + 1, insert=False)
        return 0.0 if slot < 0 else float(self.reach[slot])

    def rows(self, which: str):
        source = getattr(self, which)
        for slot in np.flatnonzero(self.keys):
            packed = int(self.keys[slot])
            key = decode_key(packed - 1)
            legal = br.legal_plays(key.own_ranks, key.count)
            if not legal:
                continue
            yield key, np.array([source[slot, fast_module._column_of(packed, int(rank))]
                                 for rank in legal], dtype=np.float64), legal


def walk(tree: br.BeliefTree, position: br.Position, belief: dict, my_seat: int,
         my_flush: bool, reach: float, out: Accumulator,
         depth: int = DEFAULT_DEPTH) -> None:
    """
    A standalone reference walker, kept for testing rather than for use.

    It re-values each subtree instead of riding along with the search — 4.9 seconds a hand
    against 0.8 — but it reaches the same nodes by an independent route, which is what makes
    "the fast path and this agree" a real check rather than a tautology.
    """
    if reach <= 0.0 or position.is_terminal:
        return
    if br.MOVE_BUCKETS - len(position.my_remaining) >= depth:
        return

    if position.turn == br.ME:
        legal = br.legal_plays(position.my_remaining, position.count)
        if not legal:
            walk(tree, br.after_our_go(position), belief, my_seat, my_flush, reach, out, depth)
            return
        if len(legal) == 1:
            child, _ = br.apply_play(position, legal[0], br.ME)
            walk(tree, child, belief, my_seat, my_flush, reach, out, depth)
            return

        values, children = [], []
        for rank in legal:
            child, scored = br.apply_play(position, rank, br.ME)
            values.append(scored + tree.value(child, belief, my_seat, my_flush)[0])
            children.append(child)
        values = np.asarray(values, dtype=np.float64)
        weights = np.asarray(tree.my_distribution(position, my_seat, my_flush, legal),
                             dtype=np.float64)
        out.observe(tree.my_key(position, my_seat, my_flush), legal, values, weights, reach,
                    float(values.max() - weights @ values))
        for child, weight in zip(children, weights):
            if weight > 0:
                walk(tree, child, belief, my_seat, my_flush, reach * float(weight), out, depth)
        return

    for child, _scored, share, child_belief in tree.their_branches(position, belief, my_seat):
        if share > 0:
            walk(tree, child, child_belief, my_seat, my_flush, reach * share, out, depth)


class WeightPolicy:
    """
    `p(a) = softmax(τ · w(a))` with `w` free, warm started from whatever the base already plays.

    Where no weight vector exists the base policy answers, so the champion still plays the
    overwhelming majority of the game and only the well-evidenced opening is taken over.
    """

    def __init__(self, base, temperature: float = 1.0,
                 min_visits: int = DEFAULT_MIN_VISITS):
        self.base = base
        self.temperature = temperature
        self.min_visits = min_visits
        self.weights: dict = {}
        #: running average of the strategies served, which is the iterate whose exploitability
        #: theory has anything to say about
        self.average: dict = {}
        self.steps = 0

    def __len__(self) -> int:
        return len(self.base)

    @property
    def covered(self) -> int:
        return len(self.weights)

    def _softmax(self, row: np.ndarray, legal) -> np.ndarray:
        values = row[list(legal)] * self.temperature
        weights = np.exp(values - values.max())
        return weights / weights.sum()

    def distribution(self, key, hand, legal) -> np.ndarray:
        row = self.weights.get(key)
        if row is None:
            return self.base.distribution(key, hand, legal)
        return self._softmax(row, legal)

    def action_values(self, key, hand, legal) -> np.ndarray:
        return self.base.action_values(key, hand, legal)

    def best(self, key, hand, legal) -> int:
        row = self.weights.get(key)
        if row is None:
            return self.base.best(key, hand, legal)
        return int(legal[int(np.argmax(row[list(legal)]))])

    def sample(self, key, hand, legal, rng) -> int:
        cumulative = np.cumsum(self.distribution(key, hand, legal))
        return int(legal[int(np.searchsorted(cumulative, rng.random()))])

    def support(self, key, legal, hand=None) -> np.ndarray:
        """Unchanged from the base — a known inconsistency, see the module docstring."""
        return self.base.support(key, legal)

    # ------------------------------------------------------------------ learning

    def visits(self, key, legal) -> float:
        try:
            return float(np.asarray(self.base.support(key, legal)).sum())
        except Exception:                                    # a base without a support signal
            return float('inf')

    def warm_start(self, key, legal, played: np.ndarray) -> np.ndarray:
        """
        Create a weight vector that reproduces what is already played.

        A softmax is invertible up to a constant, so `w = log(p) / τ` on the legal actions
        replays `p` exactly. Starting from the table's own mixture rather than from zeros means
        iteration one is the champion, and every later difference is attributable to the update
        rather than to a reinitialization.
        """
        row = np.full(NUM_RANKS, -np.inf)
        row[list(legal)] = np.log(np.maximum(played, 1e-12)) / self.temperature
        self.weights[key] = row
        return row

    def step(self, accumulator: Accumulator, rate: float) -> dict:
        """
        One ascent step on the collected advantages. Returns a small report.

        Only keys that are both *observed* and *warm* are touched; the rest keep the softmax.
        """
        touched = skipped_cold = 0
        for key, gradient in accumulator.gradient.items():
            legal = [rank for rank in range(NUM_RANKS)
                     if accumulator.strategy[key][rank] > 0 or gradient[rank] != 0]
            if not legal:
                continue
            row = self.weights.get(key)
            if row is None:
                if self.min_visits is not None and self.visits(key, legal) < self.min_visits:
                    skipped_cold += 1
                    continue
                played = accumulator.strategy[key][legal]
                row = self.warm_start(key, legal, played / played.sum())
            reach = max(accumulator.reach[key], 1e-12)
            row[legal] += rate * gradient[legal] / reach     # per-visit, so rate means one thing
            touched += 1

        self.steps += 1
        for key, row in self.weights.items():
            legal = [rank for rank in range(NUM_RANKS) if np.isfinite(row[rank])]
            served = self._softmax(row, legal)
            running = self.average.get(key)
            if running is None:
                running = self.average[key] = np.zeros(NUM_RANKS)
            running[legal] += (served - running[legal]) / self.steps
        return {'touched': touched, 'cold': skipped_cold, 'covered': len(self.weights)}

    def averaged(self):
        """The policy that plays the running average of the strategies served so far."""
        return _AveragePolicy(self)


class _AveragePolicy:
    """Serves `WeightPolicy.average`, falling back to the same base everywhere else."""

    def __init__(self, owner: WeightPolicy):
        self.owner = owner

    def __len__(self) -> int:
        return len(self.owner.base)

    def distribution(self, key, hand, legal) -> np.ndarray:
        row = self.owner.average.get(key)
        if row is None:
            return self.owner.base.distribution(key, hand, legal)
        mass = row[list(legal)]
        total = mass.sum()
        if total <= 0:
            return self.owner.base.distribution(key, hand, legal)
        return mass / total

    def action_values(self, key, hand, legal) -> np.ndarray:
        return self.owner.base.action_values(key, hand, legal)

    def best(self, key, hand, legal) -> int:
        row = self.owner.average.get(key)
        if row is None or row[list(legal)].sum() <= 0:
            return self.owner.base.best(key, hand, legal)
        return int(legal[int(np.argmax(row[list(legal)]))])

    def sample(self, key, hand, legal, rng) -> int:
        cumulative = np.cumsum(self.distribution(key, hand, legal))
        return int(legal[int(np.searchsorted(cumulative, rng.random()))])

    def support(self, key, legal, hand=None) -> np.ndarray:
        return self.owner.base.support(key, legal)


def collect_seat(policy, solution, seat: int, hands: int, seed: int,
                 depth: int = DEFAULT_DEPTH, workers: int = 1,
                 prune: float = DEFAULT_COLLECT_PRUNE) -> tuple:
    """
    One seat's pass: δ₂ and the advantages, from the same traversal.

    Returns `(result, accumulator)`. The δ₂ here is on the *collection* hands, so it is a
    training number; hold out a different seed for anything reported. `prune` defaults to the
    measurement setting, so it is at least not a second source of bias — see
    `DEFAULT_COLLECT_PRUNE` for the looser option and what it costs.

    `workers` parallelizes it. The hands are drawn up front from one generator, so the split is
    invisible to the result — and because every entry the accumulator holds is an unnormalized
    reach-weighted sum, merging the workers' tables is addition rather than an approximation of
    it (`test_nash.py` asserts a parallel run reproduces a serial one exactly).
    """
    accumulator = Accumulator()
    result = br.best_response(
        policy, solution['keep_dist'], seat, hands=hands, p_flush=solution['p_flush'],
        seed=seed, keep_discard_dist=solution.get('keep_discard_dist'),
        prune=br.PRUNE if prune is None else prune,
        collector=accumulator, collector_depth=depth, workers=workers)
    return result, accumulator


# --------------------------------------------------------------------------------------
# regret matching, and solving the opening with the tail frozen
# --------------------------------------------------------------------------------------

class RegretMatchingPolicy:
    """
    `p(a) ∝ max(R(a), 0)` over cumulative regret — the CFR update — falling back to the base
    policy at any information set with no positive regret yet.

    Two reasons to prefer this to `WeightPolicy`'s ascent for a *solve*. It is **parameter-free**:
    no step size, which matters because a step size is a second thing to sweep and confounds
    every comparison between update rules. And the quantity with a convergence argument behind it
    is the reach-weighted **average** strategy, which `Accumulator.strategy` already accumulates
    for free — `mode='average'` serves it.

    Falling back to the base rather than to uniform is deliberate: coverage is partial by design
    (only the first `depth` cards are touched), so the rest of the game must still be played by
    the trained table rather than by a coin flip.
    """

    def __init__(self, base, accumulator: Accumulator, mode: str = 'current',
                 seats=None):
        if mode not in ('current', 'average', 'fp'):
            raise ValueError(f'unknown mode {mode!r}')
        self.base = base
        self.accumulator = accumulator
        self.mode = mode
        #: restrict which seats this serves; the rest fall through to the base. Alternation
        #: needs it so a frozen side keeps playing what it played, even though both seats'
        #: strategies live in the same accumulator.
        self.seats = None if seats is None else set(seats)

    def __len__(self) -> int:
        return len(self.base)

    @property
    def covered(self) -> int:
        return len(self.accumulator)

    def _mass(self, key, legal):
        if self.seats is not None and key.seat not in self.seats:
            return None
        which = {'current': 'regret', 'average': 'strategy', 'fp': 'best'}[self.mode]
        row = self.accumulator.mass_for(key, legal, which)
        if row is None:
            return None
        return np.maximum(row, 0.0) if self.mode == 'current' else row

    def distribution(self, key, hand, legal) -> np.ndarray:
        mass = self._mass(key, legal)
        if mass is None or mass.sum() <= 0:
            return self.base.distribution(key, hand, legal)
        return mass / mass.sum()

    def action_values(self, key, hand, legal) -> np.ndarray:
        return self.base.action_values(key, hand, legal)

    def best(self, key, hand, legal) -> int:
        mass = self._mass(key, legal)
        if mass is None or mass.sum() <= 0:
            return self.base.best(key, hand, legal)
        return int(legal[int(np.argmax(mass))])

    def sample(self, key, hand, legal, rng) -> int:
        cumulative = np.cumsum(self.distribution(key, hand, legal))
        return int(legal[int(np.searchsorted(cumulative, rng.random()))])

    def support(self, key, legal, hand=None) -> np.ndarray:
        return self.base.support(key, legal)


def solve_opening(base, solution, hands: int, iterations: int, depth: int = DEFAULT_DEPTH,
                  seed: int = 11, workers: int = 1, prune: float = DEFAULT_COLLECT_PRUNE,
                  mode: str = 'current', report=None, plies: int = 0) -> tuple:
    """
    Minimize exploitability over the first `depth` cards with everything after them frozen.

    **The freeze is what makes this a solve rather than a drift.** Only keys inside the window
    are ever given a strategy; everything past it keeps playing the trained table exactly.

    Two ways to draw the window, and they are very different problems. `depth` counts **our own**
    cards, so `depth=2` spans plays 1 through 6 of the hand and about 1.26M information sets.
    `plies` counts cards of **the hand**, so `plies=2` is the lead and the reply and nothing else
    — 35,308 sets, small enough to cover rather than sample. `plies` wins when both are given.
    That fixes the continuation values as a function of the opening, which is what turns an
    open-ended self-play problem into a finite game with a floor worth measuring (§6.9.1).

    Iterating on **one fixed set of hands** is deliberate and is the point rather than a
    shortcut: the question is how low the gap can go on positions the strategy can see, which is
    a statement about the achievable minimum, not about generalization. Hold out a different seed
    to ask the other question.

    Returns `(cumulative, history)` — the accumulated regrets and strategies, and the δ₂ measured
    at each iteration *before* that iteration's update.
    """
    cumulative = Accumulator()
    history = []
    for step in range(iterations):
        policy = base if not len(cumulative) else RegretMatchingPolicy(base, cumulative, mode)
        this_pass = Accumulator()
        deltas = []
        for seat in SEATS:
            result = br.best_response(
                policy, solution['keep_dist'], seat, hands=hands,
                p_flush=solution['p_flush'], seed=seed,
                keep_discard_dist=solution.get('keep_discard_dist'),
                prune=br.PRUNE if prune is None else prune,
                collector=this_pass, collector_depth=depth, collector_plies=plies,
                workers=workers)
            deltas.append(result.delta)
        cumulative.merge(this_pass)
        history.append(tuple(deltas))
        if report is not None:
            report(step, deltas, cumulative)
    return cumulative, history


def legal_for(key: InfoKey) -> list:
    """The actions an information set permits, from the key alone."""
    return br.legal_plays(key.own_ranks, key.count)


def mixedness(accumulator: Accumulator, base=None, mode: str = 'average') -> dict:
    """
    How mixed the solved strategies are.

    The question a solve exists to answer is not only "how low does the gap go" but "does the
    minimizer actually randomize". A pure strategy everywhere would mean the softmax was simply
    mis-sharpened; genuine mixtures mean the equilibrium is not on any softmax-of-Q curve at all.
    """
    served, tops, entropies, sizes = 0, [], [], []
    which = 'strategy' if mode == 'average' else 'regret'
    for key, row, legal in accumulator.rows(which):
        if len(legal) < 2:
            continue
        mass = np.maximum(row, 0.0)
        if mass.sum() <= 0:
            continue
        probabilities = mass / mass.sum()
        served += 1
        tops.append(float(probabilities.max()))
        sizes.append(int((probabilities > 0.01).sum()))
        positive = probabilities[probabilities > 0]
        entropies.append(float(-(positive * np.log(positive)).sum()))
    if not served:
        return {'keys': 0}
    tops = np.asarray(tops)
    return {
        'keys': served,
        'mean_top': float(tops.mean()),
        'median_top': float(np.median(tops)),
        'pure_99': float((tops >= 0.99).mean()),
        'pure_95': float((tops >= 0.95).mean()),
        'mixed_80': float((tops < 0.80).mean()),
        'mixed_60': float((tops < 0.60).mean()),
        'mean_entropy': float(np.mean(entropies)),
        'mean_support': float(np.mean(sizes)),
    }


CHECKPOINT_DIR = 'minimax'


def checkpoint_path(name: str):
    """`resources/minimax/<name>.npz`, created on demand."""
    from version_3.src.core import tables

    directory = tables.RESOURCES / CHECKPOINT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f'{name}.npz'


def save_checkpoint(path, accumulator: Accumulator, history: list, config: dict) -> None:
    """
    Write a resumable snapshot, **atomically**.

    Written to a sibling temp file and renamed, because the failure this exists for is a crash,
    and a crash during the write of a checkpoint would otherwise destroy the checkpoint it was
    meant to protect. `os.replace` is atomic within a filesystem, so a reader sees either the old
    snapshot or the new one and never a half-written file.
    """
    import json
    import os
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(accumulator, FlatAccumulator):
        # already packed; store the live slots verbatim. Keys are stored with the +1 offset the
        # table uses, so a reload does not have to know that convention.
        live = np.flatnonzero(accumulator.keys)
        temporary = path.with_suffix(path.suffix + '.tmp')
        with open(temporary, 'wb') as handle:
            np.savez_compressed(
                handle, flat=np.array(1), keys=accumulator.keys[live],
                gradient=accumulator.gradient[live], regret=accumulator.regret[live],
                strategy=accumulator.strategy[live], best=accumulator.best[live],
                reach=accumulator.reach[live],
                capacity=np.array(accumulator.capacity, dtype=np.int64),
                collected=np.array(accumulator.collected),
                history=np.array(json.dumps(history)),
                config=np.array(json.dumps(config)))
        os.replace(temporary, path)
        return

    keys = list(accumulator.gradient)
    packed = np.array([encode_key(key) for key in keys], dtype=np.int64)
    empty = np.zeros((0, NUM_RANKS))

    # Through an open handle, not a path: `np.savez_compressed` appends `.npz` to any filename
    # that does not already end in it, so passing `run.npz.tmp` would write `run.npz.tmp.npz`
    # and the rename below would fail on a file that was never there.
    temporary = path.with_suffix(path.suffix + '.tmp')
    with open(temporary, 'wb') as handle:
        np.savez_compressed(
            handle,
            keys=packed,
            gradient=np.stack([accumulator.gradient[k] for k in keys]) if keys else empty,
            regret=np.stack([accumulator.regret[k] for k in keys]) if keys else empty,
            strategy=np.stack([accumulator.strategy[k] for k in keys]) if keys else empty,
            best=np.stack([accumulator.best[k] for k in keys]) if keys else empty,
            reach=np.array([accumulator.reach[k] for k in keys], dtype=np.float64),
            collected=np.array(accumulator.collected),
            history=np.array(json.dumps(history)),
            config=np.array(json.dumps(config)),
        )
    os.replace(temporary, path)


def load_checkpoint(path):
    """`(accumulator, history, config)`, or `None` when there is nothing to resume."""
    import json
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        if 'flat' in data:
            accumulator = FlatAccumulator(int(data['capacity']))
            # Read each array **once**. Indexing an `NpzFile` decompresses the whole array on
            # every access, so `data['gradient'][index]` inside the loop re-inflated seven
            # megabytes half a million times and turned a ten-second load into minutes.
            stored = {name: data[name]
                      for name in ('keys', 'gradient', 'regret', 'strategy', 'best', 'reach')}
            for index, packed in enumerate(stored['keys']):
                slot = accumulator._slot(int(packed), insert=True)
                for name in ('gradient', 'regret', 'strategy', 'best'):
                    getattr(accumulator, name)[slot] = stored[name][index]
                accumulator.reach[slot] = stored['reach'][index]
            accumulator.collected = float(data['collected'])
            return accumulator, json.loads(str(data['history'])), \
                json.loads(str(data['config']))

        accumulator = Accumulator()
        stored = {name: data[name]
                  for name in ('keys', 'gradient', 'regret', 'strategy', 'best', 'reach')}
        keys = [decode_key(int(value)) for value in stored['keys']]
        for index, key in enumerate(keys):
            accumulator.gradient[key] = stored['gradient'][index].copy()
            accumulator.regret[key] = stored['regret'][index].copy()
            accumulator.strategy[key] = stored['strategy'][index].copy()
            accumulator.best[key] = stored['best'][index].copy()
            accumulator.reach[key] = float(stored['reach'][index])
        accumulator.collected = float(data['collected'])
        history = json.loads(str(data['history']))
        config = json.loads(str(data['config']))
    return accumulator, history, config


def average_drift(accumulator: Accumulator, previous: dict) -> tuple:
    """
    How far the average strategy moved, in reach-weighted total variation, and the new snapshot.

    Reported rather than used as the stopping rule. The reach-weighted average necessarily moves
    like 1/t whether or not anything is converging, so a small drift late in a run means only
    that the run is late; it is a useful diagnostic and a bad trigger.
    """
    snapshot, moved, mass = {}, 0.0, 0.0
    for key, row, _legal in accumulator.rows('strategy'):
        total = row.sum()
        if total <= 0:
            continue
        served = row / total
        weight = accumulator.weight_of(key)
        snapshot[key] = served
        before = previous.get(key)
        if before is not None:
            moved += weight * 0.5 * float(np.abs(served - before).sum())
        mass += weight
    return (moved / mass if mass else float('nan')), snapshot


def solve_enumerated(base, solution, cycles: int, plies: int = DEFAULT_DEPTH,
                     prune: float = 1e-3, measure_prune: float = None, workers: int = 1,
                     floor: float = 0.0, limit: int = None, mode: str = 'current',
                     measure_every: int = 0, report=None, checkpoint=None,
                     resume: bool = True, tolerance: float = 0.0,
                     patience: int = 3, min_cycles: int = 5,
                     measure_average: bool = True, alternating: bool = False,
                     frozen_ply: int = 0, packed: bool = False, tail_limit: int = 0,
                     capacity: int = 1 << 20, freeze_alpha: float = 0.0) -> tuple:
    """
    Regret matching over an **enumerated** opening (DESIGN.md §6.9.4).

    `alternating` picks the update order. Simultaneous (the default) collects both seats against
    the same policy and merges at the end of the cycle; alternating folds each seat's regrets in
    before the other moves, which is the Gauss-Seidel arrangement CFR normally uses because it
    converges faster in this game class.

    **Alternating is not the default despite that**, on measured grounds: a first alternating
    run on the full enumeration took δ₂ from 0.442 to 0.979 in one cycle and its cycles were
    still lengthening at 24 minutes when it was stopped (§6.9.5). The transient is real for
    either order — regret matching's first step is pure on one observation a key — but there is
    no reason to pay the extra coupling while the more basic question, how deep a window can be
    solved at all, is open.

    **One pass is one best response.** `_our_node` maximizes, and a best response decomposes
    across information sets independently of reach, so backward induction settles every one of
    the optimizing seat's decisions in a single traversal. There is nothing to iterate *within* a
    pass; cycles only exist because the opponent then moves.

    **Holdings are enumerated, not drawn** (§6.9.3): 2,535 a seat, each carrying its true share
    of `keep_dist`, so δ₂ is an exact weighted sum with no sampling error rather than a mean over
    a sample. `floor` trades that exactness back for time by dropping the rarest holdings.

    **`prune` is looser than the measurement default on purpose.** §10.8 measured the collected
    gradient staying 0.995 cosine-aligned at 1e-3 while the value drifts by 0.014, and a solve
    only needs the direction.

    **Measuring exactly is a whole extra pass a seat, so it is not done every cycle.** Each
    solve pass already reports its own δ₂ for free, at the loose `prune` — good enough to watch a
    trajectory. `measure_every` adds an exact pass at `measure_prune` every n cycles; the default
    of 0 measures only after the last one, which halves the run for a number mostly wanted at the
    end. History rows carry `approx_<seat>` always and `<seat>` when exactly measured.

    **Read the average, not the last iterate.** Exact best response is an argmax, so a pure
    strategy; for the 13–19% of opening sets §6.9.2 found genuinely mixed, the final iterate
    cannot be the answer. `mode='average'` serves the reach-weighted average, which is the
    iterate with a convergence argument behind it.

    **Checkpointing.** `checkpoint` is a path, written atomically after every completed cycle,
    so a crash costs at most one cycle. Resuming is exact rather than approximate: with the
    holdings enumerated and `particles` unset there is no random draw anywhere in a pass, so a
    resumed run produces the same numbers as an uninterrupted one — `test_nash.py` asserts that
    rather than assuming it. The stored config is compared on resume and a mismatch raises,
    because silently continuing one solve with another's settings would be worse than starting
    over.

    **Early stopping.** With `tolerance` set, the run stops once the free per-cycle δ₂ (both
    seats, at the loose `prune`) has failed to improve on its running best by more than
    `tolerance` for `patience` consecutive cycles. The exact measurement is then taken on the
    cycle it stops at, so an early stop still ends with a real number rather than an approximate
    one. `average_drift` is reported alongside as a diagnostic but deliberately does not trigger:
    a reach-weighted average moves like 1/t whether or not anything has converged.

    **`min_cycles` exists because the signal is non-monotone by construction, not by accident.**
    Regret matching's first step sets `p ∝ max(R, 0)` on a single observation a key, which is
    *pure* on whichever action showed positive regret and therefore maximally exploitable —
    measured on the full enumeration, δ₂ more than doubled from cycle 0 to cycle 1 before
    recovering. A plateau detector reading the current iterate will happily stop inside that
    transient, so it is held off until the run has had time to leave it.

    **`measure_average` prices what is actually being produced.** The served iterate is the thing
    the free number describes, but the *average* is the iterate with a convergence argument
    behind it (§6.9.4) — so on measurement cycles both are evaluated and reported as
    `exact_<seat>` and `average_<seat>`.

    **`frozen_ply` turns the solve into dynamic programming.** Past that ply nobody deviates, so
    a tail position's value is linear in the belief and each opponent holding's contribution is
    computed once and reused however the window strategy later reshuffles the belief. The tree —
    and therefore the cache — is then held across cycles rather than rebuilt, which is the whole
    saving: measured at 60 holdings, a cold pass costs 115 s and every later one 2.1 s.

    Two consequences worth being explicit about. The cached solve is **serial**, because the
    cache is per-process state and shipping it to workers each cycle would cost more than the
    searches it saves. And the gap it reports is *window-restricted* — the best responder may
    only deviate inside the window — so it is not δ₂ and is not comparable to it. The exact
    measurement passes run unfrozen, in parallel, on a fresh tree, and those are the numbers to
    quote.

    **`packed` stores the strategy in arrays instead of dicts.** At six plies the window is 7.4M
    information sets, which is about 9.7 GB as `dict[InfoKey -> ndarray(13)]` and about 1.3 GB
    as four float32 columns behind an open-addressed table (`FlatAccumulator`). The per-pass
    collection stays a dict — a worker's block is small — and is pooled into packed storage.

    **`frozen_ply` and `packed` want opposite runs.** Freezing early gives a large tail cache and
    a large saving; freezing at six leaves only plays 7–8 in the tail, which are nearly forced,
    so the cache buys almost nothing and the run is better off unfrozen and parallel. `packed` is
    what makes the six-ply window fit at all; the DP cache is what makes a *shallow* window
    iterate quickly. Do not expect both to pay in the same configuration.

    Returns `(cumulative, history)`.
    """
    import time

    measure_prune = br.PRUNE if measure_prune is None else measure_prune
    config = {
        'plies': plies, 'prune': prune, 'measure_prune': measure_prune, 'mode': mode,
        'floor': floor, 'limit': limit, 'alternating': alternating, 'packed': packed,
        'base': f'{type(base).__name__}:{len(base)}',
    }
    holdings = {}
    for seat in SEATS:
        holdings[seat] = br.enumerate_specs(
            solution['keep_dist'], seat, solution['p_flush'],
            solution.get('keep_discard_dist'), floor=floor, limit=limit)

    cumulative = FlatAccumulator(capacity) if packed else Accumulator()
    history = []
    if checkpoint is not None and resume:
        restored = load_checkpoint(checkpoint)
        if restored is not None:
            cumulative, history, stored = restored
            if stored != config:
                raise ValueError(
                    f'checkpoint {checkpoint} was written with a different configuration '
                    f'({stored} against {config}); delete it or pass resume=False')

    previous_average: dict = {}
    best_total = float('inf')
    stalled = 0
    # one long-lived tree a seat, so the DP cache accumulates instead of being rebuilt
    trees = {seat: (br.BeliefTree(base, solution['keep_dist'], solution['p_flush'], prune)
                    if frozen_ply else None)
             for seat in SEATS}

    def serve(seats=None):
        if not len(cumulative):
            return base
        return RegretMatchingPolicy(base, cumulative, mode, seats=seats)

    for cycle in range(len(history), cycles):
        started = time.perf_counter()
        row = {'cycle': cycle}
        frozen = serve()                    # simultaneous: both seats see the same policy
        pending = []
        for seat in SEATS:
            specs, weights = holdings[seat]
            this_pass = Accumulator()
            result = br.best_response(
                frozen if not alternating else serve(),
                solution['keep_dist'], seat, p_flush=solution['p_flush'],
                keep_discard_dist=solution.get('keep_discard_dist'),
                specs=specs, weights=weights, prune=prune,
                collector=this_pass, collector_plies=plies, workers=workers,
                frozen_ply=frozen_ply, tree=trees[seat], tail_limit=tail_limit,
                freeze_alpha=freeze_alpha)
            row[f'approx_{seat}'] = result.delta
            if alternating:
                cumulative.merge(this_pass)   # before the other seat moves
            else:
                pending.append(this_pass)
        for this_pass in pending:
            cumulative.merge(this_pass)

        total = sum(row[f'approx_{seat}'] for seat in SEATS)
        if tolerance and total > best_total - tolerance:
            stalled += 1
        else:
            stalled = 0
        best_total = min(best_total, total)
        stop = bool(tolerance) and stalled >= patience and (cycle + 1) >= min_cycles

        row['drift'], previous_average = average_drift(cumulative, previous_average)
        row['stalled'] = stalled

        last = cycle == cycles - 1
        if last or stop or (measure_every and (cycle + 1) % measure_every == 0):
            for seat in SEATS:
                specs, weights = holdings[seat]
                # deliberately unfrozen and on a fresh tree: with a frozen tail the best
                # responder cannot deviate past the window, which measures something smaller
                # than δ₂ and would flatter every result here
                row[f'exact_{seat}'] = br.best_response(
                    serve(), solution['keep_dist'], seat, p_flush=solution['p_flush'],
                    keep_discard_dist=solution.get('keep_discard_dist'),
                    specs=specs, weights=weights, prune=measure_prune,
                    workers=workers).delta
                if measure_average:
                    averaged = RegretMatchingPolicy(base, cumulative, 'average')
                    row[f'average_{seat}'] = br.best_response(
                        averaged, solution['keep_dist'], seat, p_flush=solution['p_flush'],
                        keep_discard_dist=solution.get('keep_discard_dist'),
                        specs=specs, weights=weights, prune=measure_prune,
                        workers=workers).delta

        row['keys'] = len(cumulative)
        row['bytes'] = cumulative.nbytes() if packed else 0
        row['cache'] = sum(len(t.tail_cache) for t in trees.values() if t is not None)
        row['stopped_early'] = stop
        row['seconds'] = time.perf_counter() - started
        history.append(row)
        if checkpoint is not None:
            save_checkpoint(checkpoint, cumulative, history, config)
        if report is not None:
            report(row, cumulative)
        if stop:
            break
    return cumulative, history

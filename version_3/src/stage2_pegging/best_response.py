"""
The belief-state best response, and δ₂ (DESIGN.md §6.7).

Freezing one seat's strategy turns the other seat's problem into a single-agent decision
problem, so its best response is *computable* rather than something that has to be learned.
That is what makes δ₂ an oracle gap and not another estimate.

**Scope (§6.7's scope note).** Milestone 6 delivers this machinery and its structural
properties. The belief is built from `keep_dist`, so it inherits §9.4.2's blocker defect — it
puts mass on opponent hands that are impossible because the four discarded cards are not
modelled — and the policy being evaluated was trained on deals from the same sampler. Any δ₂
computed here is therefore **provisional**: good for checking the machinery, not for concluding
anything about how exploitable the profile is. Milestone 7 corrects the belief and then judges.

The structure that makes this tractable: **the play history is common knowledge**. Both players
see every card. So a node is indexed by the history, and once an observation is fixed the rules
transition is *shared* across every opponent hand — only the belief splits. The per-hand state
is recovered as `b` minus the ranks that hand has played, both of which the history determines.
"""
import functools
from dataclasses import dataclass, field

import numpy as np

from version_3.src.core import cards, pairs, pegging
from version_3.src.core.cards import RANK_VALUES
from version_3.src.core.seats import DEALER, NON_DEALER, SEAT_NAMES, SEATS
from version_3.src.stage2_pegging.policy import PILE_TAIL, InfoKey

#: the two roles inside the tree, relative to whoever is best-responding
ME, THEM = 0, 1

#: belief entries below this share of the mass are dropped; the truncated mass is carried out
#: as an explicit error term rather than silently renormalized (§6.7).
#:
#: **Tightened from 1e-4 once the search got fast enough to afford it** (§6.7.1). The old value
#: was not a far tail: a root belief holds ~2,500 hands, so the mean share is 4e-4 and the
#: threshold sat a quarter of the way below it. Measured against no pruning at all, 1e-4 biased
#: δ₂ upward by up to +0.0028 — small, but a bias in a number this project compares to three
#: decimal places. This setting leaves +0.0001 for 30% more time.
#:
#: Every δ₂ recorded before this change carries that bias; the amount is policy-dependent
#: (+0.0007 at τ=1, +0.0028 at τ=7, +0.0009 at τ=50) but far too small to reorder any comparison.
PRUNE = 1e-5

#: observation meaning "they could not play"
GO = -1

# Subtree memoization — §6.7's lever 2 — was implemented, measured, and removed.
#
# Nodes are visited 1.99 times each on average, so a memo looks like it should save ~50% of the
# work. It does not: keyed on (position, belief) it came out 6-11% *slower* at every belief-width
# threshold from 4 to 40. Building and hashing the key costs more than re-walking the subtree it
# saves, because the states that repeat are the ones with a narrow belief — and a narrow belief
# means the support has already collapsed, which means the subtree below is small. The saving is
# real but each instance of it is tiny, while the key cost is constant.
#
# What did pay, ~2x, is caching the things that repeat *within* a node rather than whole
# subtrees: the policy's answer per information set, `their_remaining`, and `score_pile`.


def legal_plays(ranks: tuple[int, ...], count: int) -> list[int]:
    """Distinct ranks playable without busting 31. Mirrors `PeggingHand._legal_for`."""
    headroom = pegging.MAX_COUNT - count
    out: list[int] = []
    for rank in ranks:
        if RANK_VALUES[rank] <= headroom and (not out or out[-1] != rank):
            out.append(rank)
    return out


def remove_rank(ranks: tuple[int, ...], rank: int) -> tuple[int, ...]:
    index = ranks.index(rank)
    return ranks[:index] + ranks[index + 1:]


@dataclass(frozen=True)
class Position:
    """
    Everything about the position that every opponent hand shares.

    What is *not* here is the opponent's remaining cards: those follow from their combo and
    `their_played`, so the belief needs to carry only the combo.
    """
    my_remaining: tuple[int, ...]
    their_played: tuple[int, ...]
    count: int
    pile: tuple[int, ...]
    turn: int
    last_player: int | None
    said_go: tuple[bool, bool]

    @property
    def is_terminal(self) -> bool:
        return not self.my_remaining and len(self.their_played) == 4


@functools.cache
def their_remaining(combo_ranks: tuple[int, ...], played: tuple[int, ...]) -> tuple[int, ...]:
    """
    `combo_ranks` minus the ranks that hand has played.

    Cached because the search asks for the same (combo, history) pair from every branch of our
    own play that reaches it, and the key space is tiny — 1820 combos times the handful of
    prefixes each can produce.
    """
    remaining = list(combo_ranks)
    for rank in played:
        remaining.remove(rank)
    return tuple(sorted(remaining))


@functools.cache
def score_pile(pile: tuple[int, ...], count: int) -> int:
    """`pegging.score_play` memoized on the pile, which repeats heavily across branches."""
    return pegging.score_play(pile, count)


def apply_play(position: Position, rank: int, mover: int) -> tuple[Position, int]:
    """Play one card. Returns the new position and the points it scored, signed for `mover`."""
    pile = position.pile + (rank,)
    count = position.count + RANK_VALUES[rank]
    scored = score_pile(pile, count)

    my_remaining = position.my_remaining
    their_played = position.their_played
    if mover == ME:
        my_remaining = remove_rank(my_remaining, rank)
    else:
        their_played = their_played + (rank,)

    if count == pegging.MAX_COUNT:
        # 31 scores 2 and resets; no go or last-card point is also due
        nxt = Position(my_remaining, their_played, 0, (), 1 - mover, None, (False, False))
    else:
        nxt = Position(my_remaining, their_played, count, pile, 1 - mover,
                       mover, position.said_go)
    return settle(nxt), scored if mover == ME else -scored


def settle(position: Position) -> Position:
    """
    Advance past states nobody can act in. Mirrors `PeggingHand._advance` for the parts that do
    not depend on the opponent's hidden cards; the parts that do are observation branches.
    """
    return position


def hand_over_points(position: Position) -> int:
    """1 for the last card, signed for ME, unless the hand closed on 31."""
    if not position.is_terminal or position.last_player is None:
        return 0
    return 1 if position.last_player == ME else -1


#: δ₂ is attributed to the move that earned it. Two ways to say which move, and they are not the
#: same partition: `MOVE_BUCKETS` indexes *which of our own four cards* this plays, while
#: bucketing by ply indexes *which card of the hand* it is, counting both players. A hand has at
#: most four of the first and eight of the second, so the vector is sized for the larger.
MOVE_BUCKETS = 4
REGRET_BUCKETS = 8
ZERO_REGRET = (0.0,) * REGRET_BUCKETS


def ply_of(position) -> int:
    """
    Which card of the hand is about to be played, counting both players, 1 for the lead.

    A coarser cut than the own-card index whenever a `go` lets one player play twice in a row —
    which is exactly why the two windows differ, and why 25,326 of the champion's fourth-card
    decisions belong to the non-dealer rather than the dealer.
    """
    return 5 - len(position.my_remaining) + len(position.their_played)


@dataclass
class BestResponseResult:
    """δ₂ for one seat, plus the bounds that sandwich it (§4.2)."""
    seat: int
    gaps: np.ndarray            # per sampled hand, V_BR - V_policy
    clairvoyant: np.ndarray     # per hand, the loose upper bound
    br_values: np.ndarray
    policy_values: np.ndarray
    nodes: int
    truncated_mass: float
    #: per hand, δ₂ attributed to which of our own four cards the decision played (§11.1.3)
    regret_by_move: np.ndarray = None
    #: per hand, its share of the seat's holding distribution. Set when the hands were
    #: **enumerated** rather than drawn (§6.9.3), which turns every mean below into an exact
    #: weighted sum and the standard error into zero.
    weights: np.ndarray = None

    @property
    def move_profile(self) -> np.ndarray:
        """Mean δ₂ per move index. Sums to `delta`."""
        if self.regret_by_move is None:
            return np.zeros(REGRET_BUCKETS)
        if self.weights is not None:
            return self.weights @ self.regret_by_move
        return self.regret_by_move.mean(axis=0)

    @property
    def move_stderr(self) -> np.ndarray:
        if self.regret_by_move is None or len(self.regret_by_move) < 2:
            return np.zeros(REGRET_BUCKETS)
        return self.regret_by_move.std(axis=0, ddof=1) / np.sqrt(len(self.regret_by_move))

    @property
    def delta(self) -> float:
        """
        δ₂ for this seat.

        A plain mean when the hands were sampled — the holdings then arrive in proportion to
        `keep_dist` and the sampling carries the weighting. An explicit weighted sum when they
        were enumerated, because enumeration visits a one-in-a-million holding exactly as often
        as a common one and averaging them flat would silently re-weight the game to uniform.
        """
        if self.weights is not None:
            return float(self.weights @ self.gaps)
        return float(self.gaps.mean())

    @property
    def stderr(self) -> float:
        """
        Standard error over holdings — **zero** for an enumerated pass.

        Not "small": the sum is over the whole support, so there is no sampling left to be
        uncertain about. What remains is belief pruning and the abstraction, neither of which
        this number ever covered.
        """
        if self.weights is not None:
            return 0.0
        return float(self.gaps.std(ddof=1) / np.sqrt(len(self.gaps))) if len(self.gaps) > 1 else 0.0

    @property
    def clairvoyant_gap(self) -> float:
        """NaN unless `best_response(..., clairvoyant=True)` asked for it."""
        return float(np.nanmean(self.clairvoyant)) if np.isfinite(self.clairvoyant).any() else float('nan')

    def describe(self) -> str:
        bound = (f'   (clairvoyant bound {self.clairvoyant_gap:.4f})'
                 if np.isfinite(self.clairvoyant).any() else '')
        return (
            f'{SEAT_NAMES[self.seat]}: delta_2 = {self.delta:.4f} +/- {self.stderr:.4f} '
            f'over {len(self.gaps)} hands{bound}   '
            f'{self.nodes:,} nodes, truncated mass {self.truncated_mass:.2e}'
        )


class BeliefTree:
    """
    Exact best response against a frozen opponent, over a belief on their keep.

    `policy` is the strategy being evaluated — used both as the opponent's frozen strategy and
    as the thing the BR is measured against, since this is a self-play profile.
    """

    def __init__(self, policy, keep_dist: np.ndarray, p_flush: np.ndarray = None,
                 prune: float = PRUNE):
        self.policy = policy
        self.keep_dist = np.asarray(keep_dist, dtype=np.float64)
        self.p_flush = (
            np.zeros_like(self.keep_dist) if p_flush is None
            else np.asarray(p_flush, dtype=np.float64)
        )
        self.prune = prune
        self.nodes = 0
        self.truncated = 0.0
        #: set per hand by `best_response`, so a view can say which cards we have played
        self._root_ranks: tuple = ()
        #: does this policy read anything the information set forgets?
        self._history_matters = hasattr(policy, 'featurize')
        #: memoized endgames for positions the opponent cannot act in
        self._alone_cache: dict = {}
        #: §6.9's accumulator, or None. When set, the search records the advantage of every
        #: action at our first `collector_depth` cards *as it values them* — the numbers are
        #: already computed for δ₂, so collecting costs a dictionary update rather than the
        #: second traversal a standalone walker needs (measured at 4.9 s a hand against 0.8).
        self.collector = None
        self.collector_depth: int = 0
        #: when set, the collection window is "the first N cards of the *hand*" rather than
        #: "our first N cards", and δ₂ is attributed the same way
        self.collector_plies: int = 0
        #: collapse any node where a policy already puts at least `1 - alpha` on one action to
        #: that action alone — §6.9.7's "obvious decision". 0 evaluates everything.
        #:
        #: This prunes the **tree**, which is the point: an unfrozen node costs a subtree
        #: evaluation per legal action, and a frozen one costs a single child. Skipping only the
        #: *update* at such a node buys nothing, because §10.8 measured collection as free.
        #:
        #: It is an approximation and it changes δ₂, so it belongs to solve passes and never to
        #: a reported exploitability — the same discipline `prune` is held to.
        self.freeze_alpha: float = 0.0
        #: nodes collapsed, and opponent branches dropped, for reporting what it bought
        self.frozen_nodes = 0
        self.frozen_branches = 0
        #: plies beyond this are a **frozen tail**: both sides play the policy there and the
        #: search stops maximizing, so the value of a tail position becomes linear in the belief
        #: and can be cached per opponent hand. 0 disables it. See `tail_value`.
        self.frozen_ply: int = 0
        #: (position, opponent hand) -> on-policy value of the rest of the hand
        self.tail_cache: dict = {}
        #: entries kept before the cache is rotated. A four-ply window reached 7.7M entries and
        #: 9.3 GB unbounded, which is what stalled §6.9.5's second arm; six plies would be worse.
        #: 0 leaves it unbounded.
        self.tail_limit: int = 0
        self._tail_cold: dict = {}
        self.tail_hits = 0
        self.tail_misses = 0

        # The policy is frozen for the duration of a search, so one information set has one
        # answer. Caching it is the single biggest win available: the lookups are ~40% of the
        # search, and many distinct opponent combos collapse onto the *same* remaining hand at
        # a given node, so the cache also folds the belief support down to its distinct
        # information sets rather than its distinct hands.
        self._distribution_cache: dict = {}

    # ------------------------------------------------------------------ belief

    def initial_belief(self, my_ranks: tuple[int, ...], my_seat: int,
                       my_discard: int = None, particles: int = None,
                       rng: np.random.Generator = None) -> dict:
        """
        Their keep, conditioned on ours. Keys are `(combo, flush_flag)`.

        Args:
            my_discard: our discard's 169-class, if known. Passing it conditions the belief on
                all **six** of our ranks rather than the four we kept — §9.4.2's correction. A
                player who threw an ace has genuinely removed it from the opponent's reach, and
                without this the belief keeps mass on hands that cannot exist.

        The flush flag rides along because the policy conditions on it (§6.3); marginalizing it
        out would lose what their play reveals about it.

        **`particles` replaces the exact support with a sample of that size.** Nothing else in
        the search changes: the recursion still takes its max once per information set over the
        whole belief, so this stays an *information-set* best response rather than collapsing to
        the clairvoyant bound. What changes is only how finely the belief is represented.

        The bias is therefore known and one-directional. The best responder maximizes against
        the belief it is shown, so a coarser belief is one it can overfit — `particles=1` is
        exactly `_clairvoyant_gap`, the loose upper bound of §4.2, and larger samples approach
        the exact value **from above**. That makes a sampled δ₂ safe to quote as an upper bound
        at any budget, which pruning is not: pruning also biases upward, but by an amount that
        depends on the policy being judged, so it cannot compare two of them.
        """
        their_seat = 1 - my_seat
        mine = np.zeros(cards.NUM_RANKS, dtype=np.int8)
        for rank in my_ranks:
            mine[rank] += 1
        if my_discard is not None:
            mine = mine + pairs.PAIR_CLASS_RANK_COUNTS[my_discard]

        feasible = (cards.RANK_COMBO_COUNTS + mine).max(axis=1) <= 4
        weights = self.keep_dist[:, their_seat] * feasible
        total = weights.sum()
        if total <= 0:
            raise ValueError('no feasible opponent keep for this hand')

        belief = {}
        for combo in np.nonzero(weights)[0]:
            share = weights[combo] / total
            flush = self.p_flush[combo, their_seat]
            if flush > 0:
                belief[(int(combo), True)] = share * flush
            if flush < 1:
                belief[(int(combo), False)] = share * (1.0 - flush)

        if particles is not None and particles < len(belief):
            belief = _resample(belief, particles,
                               np.random.default_rng(0) if rng is None else rng)
        return belief

    def their_distribution(self, combo: int, flush: bool, position: Position,
                           their_seat: int, legal: list[int]) -> np.ndarray:
        """Their action probabilities for one belief entry. See `remaining_distribution`."""
        remaining = their_remaining(cards.RANK_COMBOS[combo], position.their_played)
        return self.remaining_distribution(remaining, flush, position, their_seat, legal)

    def remaining_distribution(self, remaining: tuple, flush: bool, position: Position,
                               their_seat: int, legal: list[int]) -> np.ndarray:
        """
        Their action probabilities, keyed on what they still *hold* rather than what they kept.

        This is the level the policy actually reasons at, and the level the belief folds to.
        """
        # Checked here rather than one level down, because building the key is most of the cost
        # of asking: a forced move was still paying for an `InfoKey` it would never look up.
        if len(legal) == 1:
            return self._FORCED
        key = InfoKey(
            seat=their_seat,
            count=position.count,
            own_ranks=tuple(sorted(remaining)),
            pile_tail=position.pile[-PILE_TAIL:],
            opp_cards_left=len(position.my_remaining),
            opp_said_go=position.said_go[ME],
            flush_bucket=int(flush),
        )
        return self._cached_distribution(key, position, legal, THEM)

    def set_policy(self, policy) -> None:
        """
        Swap the policy while keeping the dynamic-programming cache.

        `tail_cache` survives deliberately. Between cycles only the *window* strategy changes;
        the frozen tail is served by the same base policy throughout, so a tail position is
        worth exactly what it was worth last cycle. `_distribution_cache` does not survive: it
        is keyed on the information set alone, so window keys would answer with last cycle's
        strategy — and it is cheap to refill, the window being the small part.

        `_alone_cache` also survives, holding positions where the opponent is out of cards,
        which are deep inside any frozen tail and therefore served by the unchanged base.
        """
        self.policy = policy
        self._history_matters = hasattr(policy, 'featurize')
        self._distribution_cache = {}

    def tail_value(self, position: Position, entry, my_seat: int, my_flush: bool) -> float:
        """
        On-policy value of the rest of the hand against one specific opponent holding.

        Memoized on the position, which is what makes the whole scheme pay: enormously many
        (our holding, window action) paths converge on the same tail position, and the frozen
        tail gives every one of them the same answer.

        Computed with the freeze lifted, or the recursion would immediately re-enter this branch
        and never reach a leaf.
        """
        cache_key = (position, entry, my_seat, my_flush)
        cached = self.tail_cache.get(cache_key)
        if cached is None and self._tail_cold:
            cached = self._tail_cold.get(cache_key)
            if cached is not None:
                self.tail_cache[cache_key] = cached      # promote on use
        if cached is not None:
            self.tail_hits += 1
            return cached
        self.tail_misses += 1

        # Two generations rather than an LRU: bounding the memory is the requirement, and an
        # exact recency order would cost a dict reordering on every one of millions of hits to
        # buy an eviction policy only slightly better than "drop whatever went unused for a
        # whole generation". Memory is bounded at twice the limit.
        if self.tail_limit and len(self.tail_cache) >= self.tail_limit:
            self._tail_cold = self.tail_cache
            self.tail_cache = {}

        frozen, self.frozen_ply = self.frozen_ply, 0
        try:
            # index 1 is the *policy* value; index 0 maximizes and would not be reusable
            value = self.value(position, {entry: 1.0}, my_seat, my_flush)[1]
        finally:
            self.frozen_ply = frozen
        self.tail_cache[cache_key] = value
        return value

    def _in_window(self, position: Position) -> bool:
        """Is this node inside the window the collector was asked for?"""
        if self.collector_plies:
            return ply_of(position) <= self.collector_plies
        return MOVE_BUCKETS - len(position.my_remaining) < self.collector_depth

    def _bucket(self, position: Position) -> int:
        """Which bucket this decision's regret is attributed to."""
        if self.collector_plies:
            return min(ply_of(position), REGRET_BUCKETS) - 1
        return MOVE_BUCKETS - len(position.my_remaining)

    def my_key(self, position: Position, my_seat: int, my_flush: bool) -> InfoKey:
        """
        The information set *we* act on here.

        Public because §6.8's regret updater needs to name the node it is accumulating against,
        and a second copy of this construction is exactly how a key drifts out of alignment with
        the table it indexes.
        """
        return InfoKey(
            seat=my_seat,
            count=position.count,
            own_ranks=tuple(sorted(position.my_remaining)),
            pile_tail=position.pile[-PILE_TAIL:],
            opp_cards_left=4 - len(position.their_played),
            opp_said_go=position.said_go[THEM],
            flush_bucket=int(my_flush),
        )

    def my_distribution(self, position: Position, my_seat: int, my_flush: bool,
                        legal: list[int]) -> np.ndarray:
        if len(legal) == 1:
            return self._FORCED
        return self._cached_distribution(
            self.my_key(position, my_seat, my_flush), position, legal, ME)

    #: a player with one legal play has no decision, so its distribution is known without asking
    _FORCED = np.ones(1, dtype=np.float64)

    def _cached_distribution(self, key: InfoKey, position: Position, legal: list[int],
                             actor: int) -> np.ndarray:
        # A forced move needs no policy at all: any distribution over a single option is 1.0.
        # This is exact for every policy, and it is where the search actually spends its time —
        # stubbing out the layer where the opponent holds one card removed 45% of the runtime
        # while the layer below it, 82% of all *node visits*, was worth only 4%. Node counts are
        # a poor proxy for cost: the cheap layer is enormous and the expensive layer is the one
        # querying the policy once per belief entry, for a card that plays itself.
        if len(legal) == 1:
            return self._FORCED
        # A policy that reads more than the key — anything feature-based — cannot share a cache
        # entry with a different history that happens to share an information set. That is
        # §9.4.4's abstraction showing through: the key is *defined* to forget the history, so
        # caching on it is exactly right for a tabular policy and wrong for anything richer.
        # `_root_ranks` belongs in the key because it changes per hand and the view derives our
        # played cards from it. Leaving it out let one hand's entries answer the next hand's
        # queries — invisible in serial, and caught only because a parallel run, which divides
        # the hands differently, disagreed in the fourth decimal.
        cache_key = key if not self._history_matters else (
            key, actor, position.their_played, position.my_remaining, self._root_ranks)
        cached = self._distribution_cache.get(cache_key)
        if cached is None:
            cached = self.policy.distribution(
                key, _HandView(position, key, actor, self._root_ranks), legal)
            self._distribution_cache[cache_key] = cached
        return cached

    # ------------------------------------------------------------------ the recursion

    def value(self, position: Position, belief: dict, my_seat: int,
              my_flush: bool, reach: float = 1.0) -> tuple[float, float, tuple]:
        """
        `(V_BR, V_policy, regret_by_move)` for this node, as a differential to the end of the hand.

        One pass returns both values: the tree is the same, and only the rule at *our* nodes
        differs — a max for the best response, an expectation for the policy we actually play.

        **`regret_by_move` attributes the difference between them to the move that caused it.**
        Take the hybrid policies "play π for our first k decisions, then play the best response":
        consecutive members differ at exactly one decision, so the whole of V_BR − V_π
        telescopes into a sum of one-step deviations. The term at a node is
        `max_a Q_BR(a) − Σ_a π(a) Q_BR(a)` — what following π *here* costs when the best
        response is played everywhere after — weighted by the chance of reaching that node with
        π playing our earlier moves. Written compositionally, as a vector returned alongside the
        values, it needs no reach probability threaded through the recursion and stays
        memoizable, and it sums to δ₂ by construction rather than by approximation
        (`test_best_response.py` asserts exactly that).
        """
        self.nodes += 1
        if position.is_terminal:
            end = hand_over_points(position)
            return float(end), float(end), ZERO_REGRET

        # Once they are out of cards the position carries no uncertainty: the belief is
        # irrelevant, nobody answers, and what is left is a deterministic play-out of our own
        # hand. Instrumenting the search found **81.7% of all node visits** in exactly that
        # state, with a median belief size of one.
        #
        # So it is memoized rather than *reimplemented*. Writing a closed-form endgame was tried
        # and produced a different δ₂ — it hardcoded `opp_said_go`, which resets whenever the
        # count does. The rules are subtle enough that a second copy of them drifts, and the one
        # here is the copy that is already tested. Caching the real recursion keeps the answer
        # exact by construction and still collects the win, because the same tails recur
        # constantly across the branches above them.
        # The memo is keyed on the position alone, which is right for a *value* and wrong for a
        # reach-weighted accumulation: a hit returns the value and would silently skip the
        # regrets underneath it. So it is bypassed while a collector is attached and we are
        # still inside its window. That state — they are out of cards while we hold three or
        # four — is rare, so the memo keeps essentially all of its win.
        if len(position.their_played) == 4 and not (
                self.collector is not None and self._in_window(position)):
            endgame_key = (position, my_seat, my_flush)
            cached = self._alone_cache.get(endgame_key)
            if cached is None:
                cached = (self._our_node(position, belief, my_seat, my_flush, reach)
                          if position.turn == ME
                          else self._their_node(position, belief, my_seat, my_flush, reach))
                self._alone_cache[endgame_key] = cached
            return cached

        # A frozen tail is the dynamic-programming boundary. Past it nobody deviates, so the
        # value of a position is a plain expectation over the belief — **linear in it** — and
        # each opponent hand's contribution can be computed once and reused however the window
        # strategy later reshuffles the belief. That linearity is exactly what maximizing
        # destroys: `max` over a belief-weighted sum does not decompose, which is why the tail
        # has to stop best-responding for any of this to be cacheable.
        if self.frozen_ply and ply_of(position) > self.frozen_ply:
            total = 0.0
            for entry, weight in belief.items():
                if weight:
                    total += weight * self.tail_value(position, entry, my_seat, my_flush)
            return total, total, ZERO_REGRET

        if position.turn == ME:
            return self._our_node(position, belief, my_seat, my_flush, reach)
        return self._their_node(position, belief, my_seat, my_flush, reach)

    def _our_node(self, position: Position, belief: dict, my_seat: int,
                  my_flush: bool, reach: float = 1.0) -> tuple[float, float, tuple]:
        legal = legal_plays(position.my_remaining, position.count)
        if not legal:
            return self._our_go(position, belief, my_seat, my_flush, reach)

        # asked before the children rather than after them, because each child's reach is this
        # node's reach times the weight of the action that leads to it
        weights = self.my_distribution(position, my_seat, my_flush, legal)

        # §6.9.7's freeze, and the reason it is applied *here*: the policy's own distribution
        # already names the preferred action, so a decided node can be collapsed before a single
        # child is valued. That turns up to four subtree evaluations into one, compounding down
        # the tree — which is the saving. Doing it after valuing the children would save nothing.
        if self.freeze_alpha and len(legal) > 1:
            top = int(np.argmax(weights))
            if float(weights[top]) >= 1.0 - self.freeze_alpha:
                self.frozen_nodes += 1
                child, scored = apply_play(position, legal[top], ME)
                br, on_policy, regret = self.value(child, belief, my_seat, my_flush, reach)
                return scored + br, scored + on_policy, regret

        br_children, policy_children, child_regrets = [], [], []
        for index, rank in enumerate(legal):
            child, scored = apply_play(position, rank, ME)
            br, on_policy, regret = self.value(child, belief, my_seat, my_flush,
                                               reach * float(weights[index]))
            br_children.append(scored + br)
            policy_children.append(scored + on_policy)
            child_regrets.append(regret)

        best = max(br_children)

        # what π costs *at this node alone*, with the best response played from here on. A
        # forced move contributes exactly zero, since the max and the mean are the same number.
        local = best - float(np.dot(weights, br_children))

        if (self.collector is not None and len(legal) > 1 and self._in_window(position)):
            values = np.asarray(br_children, dtype=np.float64)
            self.collector.observe(
                self.my_key(position, my_seat, my_flush), legal, values,
                np.asarray(weights, dtype=np.float64), reach, local)
        # π's own reach weights carry the subtree terms, which is what makes the sum telescope
        totals = [0.0] * REGRET_BUCKETS
        for weight, regret in zip(weights, child_regrets):
            if weight:
                for index in range(REGRET_BUCKETS):
                    totals[index] += weight * regret[index]
        totals[self._bucket(position)] += local
        return best, float(np.dot(weights, policy_children)), tuple(totals)

    def _our_go(self, position: Position, belief: dict, my_seat: int,
                my_flush: bool, reach: float = 1.0) -> tuple[float, float, tuple]:
        """We cannot play. Whether that ends the count depends on their hand, so it splits."""
        return self._their_node(after_our_go(position), belief, my_seat, my_flush, reach)

    def _their_node(self, position: Position, belief: dict, my_seat: int,
                    my_flush: bool, reach: float = 1.0) -> tuple[float, float, tuple]:
        """
        They act. Split the belief by what we observe, and recurse on each branch.

        **Dicts, deliberately.** This is the hot loop, and the obvious optimization — hold the
        belief as parallel numpy arrays and do the grouping and branching with vectorized ops —
        was tried and came out **3.3x slower** for a tabular policy. The reason is the belief's
        shape: it starts at ~2,500 entries but Bayes narrows it immediately, so the *median*
        `_their_node` call sees **13 entries** and 93% see 32 or fewer. At that size `np.unique`
        and fancy indexing cost more than the python they replace, which is the same lesson the
        feature groups taught (§6.8.4).
        """
        branches = self._branches_of(position, belief, my_seat)
        total = sum(sum(bucket.values()) for bucket in branches.values())
        if total <= 0:
            end = hand_over_points(position)
            return float(end), float(end), ZERO_REGRET

        br_value = policy_value = 0.0
        totals = [0.0] * REGRET_BUCKETS
        for child, scored, share, child_belief in self._split(branches, total, position):
            br, on_policy, regret = self.value(child, child_belief, my_seat, my_flush,
                                               reach * share)
            br_value += share * (scored + br)
            policy_value += share * (scored + on_policy)
            for index in range(REGRET_BUCKETS):
                totals[index] += share * regret[index]
        return br_value, policy_value, tuple(totals)


    def _branches_of(self, position: Position, belief: dict, my_seat: int) -> dict:
        """Group the belief by what we would *observe* them do next."""
        their_seat = 1 - my_seat
        branches: dict[int, dict] = {}

        # Fold the belief onto its distinct information sets before asking the policy anything:
        # many original combos collapse to the same remaining hand once their played cards are
        # removed, and the policy's answer depends only on that remainder and the flush flag.
        folded: dict = {}
        for (combo, flush), weight in belief.items():
            remaining = their_remaining(cards.RANK_COMBOS[combo], position.their_played)
            folded.setdefault((remaining, flush), []).append(((combo, flush), weight))

        for (remaining, flush), members in folded.items():
            legal = legal_plays(remaining, position.count)
            if not legal:
                bucket = branches.setdefault(GO, {})
                for entry, weight in members:
                    bucket[entry] = bucket.get(entry, 0.0) + weight
                continue
            probabilities = self.remaining_distribution(remaining, flush, position,
                                                        their_seat, legal)
            if self.freeze_alpha and len(legal) > 1:
                top = int(np.argmax(probabilities))
                if float(probabilities[top]) >= 1.0 - self.freeze_alpha:
                    # they are taken to play it outright, so the belief splits one way instead
                    # of four — this is the half of the freeze that stops the tree fanning out
                    self.frozen_branches += len(legal) - 1
                    collapsed = np.zeros(len(legal))
                    collapsed[top] = 1.0
                    probabilities = collapsed
            for rank, probability in zip(legal, probabilities):
                if probability <= 0:
                    continue
                bucket = branches.setdefault(rank, {})
                for entry, weight in members:
                    bucket[entry] = bucket.get(entry, 0.0) + weight * probability
        return branches

    def _split(self, branches: dict, total: float, position: Position) -> list:
        """
        Their branches as `(child, scored, share, child_belief)`.

        Split out of `_their_node` so §6.8's regret walker can follow the *same* belief updates
        rather than carrying its own copy of them — the recurring failure in this codebase is a
        second implementation that drifts, and a belief that drifted would be invisible.
        """
        out = []
        for observation, bucket in branches.items():
            mass = sum(bucket.values())
            if mass <= 0.0:
                # Every entry underflowed to zero. A branch is created whenever the policy gives
                # its action *any* probability, and `belief_weight * probability` can round to
                # zero when both are tiny — which a sharp softmax makes routine, since
                # `exp(-large)` is denormal rather than exactly zero. Dividing by that mass in
                # `_renormalize` produced NaN and poisoned the whole gap; the branch carries no
                # probability, so dropping it changes nothing else (`total` already counts it
                # as zero).
                continue
            child_belief = self._renormalize(bucket, mass)
            if observation == GO:
                child, scored = self._apply_their_go(position)
            else:
                child, scored = apply_play(position, observation, THEM)
            out.append((child, scored, mass / total, child_belief))
        return out

    def their_branches(self, position: Position, belief: dict, my_seat: int) -> list:
        """`_their_node`'s belief split, for a caller that wants to walk it without valuing it."""
        branches = self._branches_of(position, belief, my_seat)
        total = sum(sum(bucket.values()) for bucket in branches.values())
        if total <= 0:
            return []
        return self._split(branches, total, position)

    def _apply_their_go(self, position: Position) -> tuple[Position, int]:
        """They cannot play. If we cannot either, the go is scored and the count resets."""
        said = (position.said_go[ME], True)
        if legal_plays(position.my_remaining, position.count):
            return Position(position.my_remaining, position.their_played, position.count,
                            position.pile, ME, position.last_player, said), 0

        scored = 0
        if position.last_player is not None:
            scored = 1 if position.last_player == ME else -1
            leader = 1 - position.last_player
        else:
            leader = ME
        return Position(position.my_remaining, position.their_played, 0, (), leader,
                        None, (False, False)), scored

    def _renormalize(self, bucket: dict, mass: float) -> dict:
        """Normalize, dropping negligible entries and recording the mass lost (§6.7)."""
        out = {}
        kept = 0.0
        for key, weight in bucket.items():
            share = weight / mass
            if share < self.prune:
                self.truncated += weight
                continue
            out[key] = share
            kept += share
        if not out:   # everything was tiny; keep the largest so the branch stays alive
            key = max(bucket, key=bucket.get)
            return {key: 1.0}
        return {key: value / kept for key, value in out.items()}


def _resample(belief: dict, particles: int, rng: np.random.Generator) -> dict:
    """
    A `particles`-sized particle approximation of `belief`.

    Drawn with replacement and re-weighted by multiplicity, which is the standard estimator and
    keeps the support honest: a hand that is twice as likely tends to appear twice as often
    rather than being given twice the weight by fiat.
    """
    keys = list(belief)
    probabilities = np.fromiter((belief[key] for key in keys), dtype=np.float64, count=len(keys))
    probabilities = probabilities / probabilities.sum()

    drawn = rng.choice(len(keys), size=particles, replace=True, p=probabilities)
    counts = np.bincount(drawn, minlength=len(keys))
    live = np.flatnonzero(counts)
    return {keys[index]: float(counts[index]) / particles for index in live}


class _HandView:
    """
    A stand-in for `PeggingHand`, built from the shared position and the acting information set.

    The tree has no `PeggingHand` — its whole point is that the opponent's cards are a belief
    rather than a fact — so a policy is given this instead.

    It began as just `count` and `pile`, which is all the tabular heuristic prior reads. That
    quietly made the referee **not** model-agnostic: §6.8.3 leans on δ₂ being unbiased between a
    table and a network, and a feature-based policy could not be evaluated here at all.

    **`actor` is a tree perspective (`ME`/`THEM`), not a seat or a role.** An earlier version
    tested `key.seat == ME`, comparing a pegging *role* against a perspective constant that
    happens to share the integers 0 and 1 — so the play history was attached to whichever seat
    was the non-dealer rather than to the player being asked. The symptom was quiet: history
    features read as populated in 80% of training queries and 3% of evaluation ones, so the
    model fitted weights the referee never exercised.
    """

    __slots__ = ('count', 'pile', 'to_act', 'hands', 'history', '_said_go')

    def __init__(self, position: Position, key: InfoKey = None, actor: int = ME,
                 root_ranks: tuple = ()):
        self.count = position.count
        self.pile = list(position.pile)
        if key is None:
            self.to_act = ME
            self.hands = {ME: list(position.my_remaining), THEM: []}
            self.history = ()
            self._said_go = {ME: False, THEM: False}
            return

        them = 1 - key.seat
        self.to_act = key.seat
        # the opponent's holding is a *belief* here; only its size is a fact, and only its size
        # is ever read
        self.hands = {key.seat: list(key.own_ranks),
                      them: [None] * int(key.opp_cards_left)}
        self._said_go = {key.seat: False, them: bool(key.opp_said_go)}

        # what the tree-side "me" has played, which the position records only by omission
        my_played = list(root_ranks)
        for rank in position.my_remaining:
            if rank in my_played:
                my_played.remove(rank)

        shown_by_them = position.their_played if actor == ME else tuple(my_played)
        shown_by_me = tuple(my_played) if actor == ME else position.their_played
        self.history = tuple(
            [pegging.PegPlay(seat=them, rank=int(rank), count_after=0, points=0,
                             reason=None, starts_count=False) for rank in shown_by_them]
            + [pegging.PegPlay(seat=key.seat, rank=int(rank), count_after=0, points=0,
                               reason=None, starts_count=False) for rank in shown_by_me]
        )

    def said_go(self, seat: int) -> bool:
        return bool(self._said_go.get(seat, False))



def after_our_go(position: Position) -> Position:
    """The position once we have said go. Shared so a walker and the valuer agree on it."""
    return Position(position.my_remaining, position.their_played, position.count,
                    position.pile, THEM, position.last_player,
                    (True, position.said_go[THEM]))


def draw_specs(keep_dist: np.ndarray, seat: int, hands: int, p_flush: np.ndarray,
               seed: int, keep_discard_dist: np.ndarray = None) -> list:
    """
    The evaluation hands, drawn up front from one generator.

    Shared with §6.9's regret collection so that "the hands δ₂ is measured on" and "the hands the
    updater trains on" are the same construction with different seeds, rather than two samplers
    that could drift apart.
    """
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(keep_dist[:, seat])
    cdf /= cdf[-1]
    flush = (np.zeros_like(keep_dist) if p_flush is None else np.asarray(p_flush))[:, seat]

    discard_cdf = None
    if keep_discard_dist is not None:
        rows = keep_discard_dist[:, :, seat].sum(axis=1, keepdims=True)
        discard_cdf = np.cumsum(
            np.divide(keep_discard_dist[:, :, seat], rows, where=rows > 0,
                      out=np.zeros_like(keep_discard_dist[:, :, seat])), axis=1)

    specs = []
    for _ in range(hands):
        combo = int(np.searchsorted(cdf, rng.random()))
        my_discard = None
        if discard_cdf is not None and discard_cdf[combo, -1] > 0:
            my_discard = int(np.searchsorted(
                discard_cdf[combo], rng.random() * discard_cdf[combo, -1]))
        specs.append((tuple(int(r) for r in cards.RANK_COMBOS[combo]),
                      bool(rng.random() < flush[combo]), my_discard,
                      int(rng.integers(1 << 31))))
    return specs


def enumerate_specs(keep_dist: np.ndarray, seat: int, p_flush: np.ndarray = None,
                    keep_discard_dist: np.ndarray = None,
                    floor: float = 0.0, limit: int = None) -> tuple:
    """
    Every starting holding a seat can have, with its probability — the opening, exhaustively.

    §6.9.3 measured what the opening actually is: 2,522 `(rank combo, flush)` pairs a seat, and
    nothing else, because a hand samples only our keep. Enumerating them replaces Monte Carlo
    over holdings with an exact expectation, and covers the window with no coupon-collector
    tail. The factor of thirteen that makes the dealer's reply set larger is *not* enumerated —
    the search already branches over every possible lead inside one hand.

    Returns `(specs, weights)`, weights summing to one.

    `limit` keeps the `n` most likely holdings and renormalizes — the useful knob, because it
    says exactly how much work a pass will be. `floor` drops holdings below a share of the mass
    instead, which is a blunter instrument than it looks: no single holding carries as much as 1%,
    so a floor of 0.01 keeps *nothing*.

    The discard is taken as the **most likely** one for each keep rather than sampled: the
    holding is the unit being enumerated, and drawing its discard would put the sampling noise
    straight back in.
    """
    weights = np.asarray(keep_dist[:, seat], dtype=np.float64)
    total = weights.sum()
    if total <= 0:
        raise ValueError(f'seat {seat} has no keep mass')
    weights = weights / total

    flush_prob = (np.zeros_like(keep_dist) if p_flush is None
                  else np.asarray(p_flush))[:, seat]

    best_discard = None
    if keep_discard_dist is not None:
        block = keep_discard_dist[:, :, seat]
        best_discard = np.where(block.sum(axis=1) > 0, block.argmax(axis=1), -1)

    specs, mass = [], []
    for combo in np.flatnonzero(weights):
        ranks = tuple(int(r) for r in cards.RANK_COMBOS[combo])
        discard = None
        if best_discard is not None and best_discard[combo] >= 0:
            discard = int(best_discard[combo])
        for flush, share in ((False, 1.0 - flush_prob[combo]), (True, flush_prob[combo])):
            weight = weights[combo] * share
            if weight <= floor:
                continue
            specs.append((ranks, flush, discard, 0))
            mass.append(weight)

    mass = np.asarray(mass, dtype=np.float64)
    if limit is not None and limit < len(specs):
        keep = np.argsort(-mass)[:limit]
        specs = [specs[index] for index in keep]
        mass = mass[keep]
    return specs, mass / mass.sum()


def root_position(my_ranks: tuple[int, ...], my_seat: int) -> Position:
    """The start of a hand: the non-dealer leads."""
    leader = ME if my_seat == NON_DEALER else THEM
    return Position(tuple(sorted(my_ranks)), (), 0, (), leader, None, (False, False))


def best_response(policy, keep_dist: np.ndarray, seat: int, hands: int = 100,
                  p_flush: np.ndarray = None, seed: int = 0,
                  prune: float = PRUNE, clairvoyant: bool = False,
                  keep_discard_dist: np.ndarray = None,
                  particles: int = None, workers: int = 1,
                  collector=None, collector_depth: int = 0,
                  collector_plies: int = 0, specs=None, weights=None,
                  frozen_ply: int = 0, tree=None,
                  tail_limit: int = 0, freeze_alpha: float = 0.0) -> BestResponseResult:
    """
    δ₂ for `seat`: the gain a best responder makes against `policy`.

    **The best responder never sees the opponent's cards.** It knows their *strategy* and the
    prior over their hands, and reasons from "if I play X, they answer with Y at probability p,
    given hand prior Z" — which is what the belief carries. The max in `_our_node` is taken once
    per information set, over children evaluated under the whole belief, so a single action is
    chosen for every opponent hand at once. Their node then splits the belief by Bayes on the
    rank actually observed. That is what makes this an information-set best response rather than
    a clairvoyant one.

    Hands are sampled from `keep_dist[:, seat]` — the real prior, never a regularized or
    coverage distribution (§6.7). Exploitability is what an opponent gains *in real play*, so it
    has to be weighted by how often each hand actually occurs.

    Args:
        clairvoyant: also compute §4.2's upper bound. Off by default on two grounds: it is loose
            by construction, since it folds in the irreducible cost of not seeing their cards
            rather than measuring strategic error; and it costs one full tree pass **per belief
            entry**, so with a support in the hundreds it dominates everything else. Useful once
            as a sanity sandwich, not as a routine measurement.
    """
    rng = np.random.default_rng(seed)
    if tree is None:
        tree = BeliefTree(policy, keep_dist, p_flush, prune)
    else:
        # reusing a tree is what makes the DP cache pay: it is per-process state that would
        # otherwise be rebuilt, and thrown away, on every cycle
        tree.set_policy(policy)
        workers = 1
    # §6.9: the same pass that measures the gap can record which way to move.
    tree.frozen_ply = frozen_ply
    tree.tail_limit = tail_limit
    tree.freeze_alpha = freeze_alpha
    if collector is not None:
        tree.collector = collector
        tree.collector_depth = collector_depth
        tree.collector_plies = collector_plies


    cdf = np.cumsum(keep_dist[:, seat])
    cdf /= cdf[-1]
    flush_prob = tree.p_flush[:, seat]

    # §9.4.2: with the joint we also know what we threw, so the belief can rule out hands that
    # need one of those cards
    discard_cdf = None
    if keep_discard_dist is not None:
        rows = keep_discard_dist[:, :, seat].sum(axis=1, keepdims=True)
        discard_cdf = np.cumsum(
            np.divide(keep_discard_dist[:, :, seat], rows, where=rows > 0,
                      out=np.zeros_like(keep_discard_dist[:, :, seat])), axis=1)

    # Draw every hand up front, from the one generator. Two reasons: the deals are then
    # identical whatever `workers` is set to, so a parallel run and a serial one produce the
    # same number rather than merely a similar one; and each hand becomes an independent unit
    # of work, which is what makes the search parallelizable at all.
    #
    # `specs` may instead be supplied. §6.9.3: the sampled quantity is only our keep, and there
    # are 2,522 of those a seat, so the opening can be **enumerated** rather than drawn — which
    # removes the sampling error from δ₂ entirely and is the only way to cover the window
    # without a coupon-collector tail. `enumerate_specs` builds them.
    if specs is None:
        specs = []
        for _ in range(hands):
            combo = int(np.searchsorted(cdf, rng.random()))
            my_ranks = tuple(int(r) for r in cards.RANK_COMBOS[combo])
            my_flush = bool(rng.random() < flush_prob[combo])

            my_discard = None
            if discard_cdf is not None and discard_cdf[combo, -1] > 0:
                my_discard = int(np.searchsorted(
                    discard_cdf[combo], rng.random() * discard_cdf[combo, -1]))
            # the belief's own draw must not depend on how the work is divided
            specs.append((my_ranks, my_flush, my_discard, int(rng.integers(1 << 31))))
    else:
        specs = list(specs)

    if workers and workers > 1 and len(specs) > 1:
        return _parallel(policy, keep_dist, seat, specs, p_flush, prune, clairvoyant,
                         particles, workers, collector, collector_depth, collector_plies,
                         weights, freeze_alpha)

    gaps, bounds, br_values, policy_values, regrets = [], [], [], [], []
    for index, spec in enumerate(specs):
        gap, bound, br, on_policy, regret = _one_hand(
            tree, seat, spec, particles, clairvoyant,
            1.0 if weights is None else float(weights[index]))
        gaps.append(gap)
        br_values.append(br)
        policy_values.append(on_policy)
        regrets.append(regret)
        if clairvoyant:
            bounds.append(bound)

    return BestResponseResult(
        seat=seat,
        gaps=np.array(gaps),
        clairvoyant=np.array(bounds) if bounds else np.full(len(gaps), np.nan),
        br_values=np.array(br_values),
        policy_values=np.array(policy_values),
        regret_by_move=np.array(regrets, dtype=np.float64),
        weights=None if weights is None else np.asarray(weights, dtype=np.float64),
        nodes=tree.nodes,
        truncated_mass=tree.truncated,
    )


def _one_hand(tree: BeliefTree, seat: int, spec, particles, clairvoyant,
              weight: float = 1.0) -> tuple:
    """
    One hand's δ₂, given a drawn hand. The unit of work, serial or parallel.

    `weight` enters as the **root reach**, which is the whole trick: reach multiplies every
    quantity the collector accumulates and nothing the recursion returns, so passing a holding's
    probability here weights the regrets correctly without touching the decomposition, which
    stays a per-hand conditional that sums to that hand's own gap.
    """
    my_ranks, my_flush, my_discard, belief_seed = spec
    tree._root_ranks = my_ranks
    belief = tree.initial_belief(my_ranks, seat, my_discard, particles=particles,
                                 rng=np.random.default_rng(belief_seed))
    position = root_position(my_ranks, seat)
    br, on_policy, regret = tree.value(position, belief, seat, my_flush, weight)
    bound = (_clairvoyant_gap(tree, position, belief, seat, my_flush, on_policy)
             if clairvoyant else np.nan)
    return br - on_policy, bound, br, on_policy, regret


#: set once per worker process, so a policy is shipped to each worker once rather than per hand
_WORKER: dict = {}


def _worker_init(policy_path, keep_dist, p_flush, prune, seat, particles, clairvoyant,
                 collector_depth: int = 0, collector_plies: int = 0,
                 freeze_alpha: float = 0.0) -> None:
    import pickle

    with open(policy_path, 'rb') as handle:
        policy = pickle.load(handle)
    _WORKER['tree'] = BeliefTree(policy, keep_dist, p_flush, prune)
    _WORKER['seat'] = seat
    _WORKER['particles'] = particles
    _WORKER['clairvoyant'] = clairvoyant
    _WORKER['collector_depth'] = collector_depth
    _WORKER['collector_plies'] = collector_plies
    # the tree is built here, so anything that changes how it searches has to arrive here too;
    # `collector_plies` was missed the same way once already
    _WORKER['tree'].freeze_alpha = freeze_alpha


def _worker_hand(spec) -> tuple:
    tree = _WORKER['tree']
    result = _one_hand(tree, _WORKER['seat'], spec, _WORKER['particles'],
                       _WORKER['clairvoyant'])
    return result + (tree.nodes, tree.truncated)


def _worker_chunk(job) -> tuple:
    """
    A block of hands and, if one was asked for, the accumulator they filled.

    Collection is per-worker mutable state, so the unit of work has to be a block rather than a
    hand: the empty accumulator crosses in the job, the worker fills it over its whole block,
    and the parent merges what comes back. Blocks are small multiples of the worker count so
    that a hand costing several times its neighbour still cannot idle the pool for long.
    """
    specs, empty = job          # specs are (spec, weight) pairs
    tree = _WORKER['tree']
    if empty is not None:
        tree.collector = empty
        tree.collector_depth = _WORKER['collector_depth']
        tree.collector_plies = _WORKER['collector_plies']
    out = [_one_hand(tree, _WORKER['seat'], spec, _WORKER['particles'],
                     _WORKER['clairvoyant'], weight) for spec, weight in specs]
    return out, empty, tree.nodes, tree.truncated


def _parallel(policy, keep_dist, seat, specs, p_flush, prune, clairvoyant,
              particles, workers, collector=None, collector_depth: int = 0,
              collector_plies: int = 0, weights=None,
              freeze_alpha: float = 0.0) -> BestResponseResult:
    """
    Evaluate the hands across processes.

    Hands are independent tree searches over a shared, frozen policy, so this is the one part of
    δ₂ that parallelizes cleanly — and it is the part that costs seconds. Processes rather than
    threads because the work is pure python and the GIL would serialize it.

    The policy crosses to each worker **once**, through the initializer, rather than with every
    task: a trained tabular policy is hundreds of thousands of entries, and pickling it per hand
    would cost more than the hand. Work is handed out in small blocks rather than whole shares,
    because hands differ several-fold in cost and a static split would leave workers idle.

    §6.9's regret collection rides along. It is per-worker mutable state, which is why the unit
    of work is a block: an empty accumulator crosses in each job and the filled one comes back
    to be merged. Since the collection itself is free — measured at 21.9 s against 22.4 s for
    the same ten hands without it — parallelizing the search parallelizes the updater with it.
    """
    import concurrent.futures as futures
    import pickle
    import tempfile

    # Through a file, not through `initargs`. A trained tabular policy pickles to 130 MB and
    # takes 2.2 s to load; sending that down a pipe to each of fourteen workers costs more than
    # the search it is meant to speed up. Written once, every worker reads the same bytes.
    gaps, bounds, br_values, policy_values, regrets = [], [], [], [], []
    nodes = 0
    truncated = 0.0
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as handle:
        pickle.dump(policy, handle, protocol=pickle.HIGHEST_PROTOCOL)
        policy_path = handle.name

    paired = list(zip(specs, np.ones(len(specs)) if weights is None else weights))
    blocks = max(1, min(len(specs), workers * 4))
    edges = np.linspace(0, len(specs), blocks + 1).astype(int)
    jobs = [(paired[edges[i]:edges[i + 1]],
             None if collector is None else type(collector)())
            for i in range(blocks) if edges[i + 1] > edges[i]]

    try:
        with futures.ProcessPoolExecutor(
                max_workers=workers, initializer=_worker_init,
                initargs=(policy_path, keep_dist, p_flush, prune, seat, particles,
                          clairvoyant, collector_depth, collector_plies,
                          freeze_alpha)) as pool:
            for block, filled, worker_nodes, worker_truncated in pool.map(_worker_chunk, jobs):
                for gap, bound, br, on_policy, regret in block:
                    gaps.append(gap)
                    br_values.append(br)
                    policy_values.append(on_policy)
                    regrets.append(regret)
                    if clairvoyant:
                        bounds.append(bound)
                if filled is not None:
                    collector.merge(filled)
                nodes = max(nodes, worker_nodes)
                truncated += worker_truncated
    finally:
        import os
        os.unlink(policy_path)

    return BestResponseResult(
        seat=seat,
        gaps=np.array(gaps),
        clairvoyant=np.array(bounds) if bounds else np.full(len(gaps), np.nan),
        br_values=np.array(br_values),
        policy_values=np.array(policy_values),
        regret_by_move=np.array(regrets, dtype=np.float64),
        weights=None if weights is None else np.asarray(weights, dtype=np.float64),
        nodes=nodes,
        truncated_mass=truncated,
    )


def _clairvoyant_gap(tree: BeliefTree, position: Position, belief: dict, seat: int,
                     my_flush: bool, policy_value: float) -> float:
    """
    The loose upper bound of §4.2: what we could gain if we could see their cards.

    Same recursion with the belief collapsed to one hand at a time, so the max sits at the
    (history, their-hand) pair rather than at our information set. It folds in the irreducible
    cost of not seeing their cards, which is why it bounds rather than measures.
    """
    total = 0.0
    for (combo, flush), weight in belief.items():
        br = tree.value(position, {(combo, flush): 1.0}, seat, my_flush)[0]
        total += weight * br
    return total - policy_value

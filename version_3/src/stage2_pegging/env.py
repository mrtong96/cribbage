"""
Deal sampling and episode rollout for the pegging phase (DESIGN.md §6.5).

This is where goal 2's coupling lives: the learner trains on hands drawn from the `keep_dist`
stage 1 induced, not on uniform random hands, so it learns to peg the hands that actually
occur under the current discard policy.

Two deliberate approximations: §9.4.2, the seats' keeps are drawn independently from their
marginals and rejected only on rank feasibility; and §9.4.3's flush flag. The unbiased
alternative — deal 6+6 and run both discard policies — is slower and belongs in a validation
harness rather than the training path.
"""
from dataclasses import dataclass, field

import numpy as np

from version_3.src.core import cards, pairs, pegging
from version_3.src.core.pegging import PegReason
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.stage2_pegging import policy as policy_module
from version_3.src.stage2_pegging.policy import InfoKey, info_key

#: no rank can appear more than four times across the cards on the table
MAX_PER_RANK = 4
#: `cards.RANK_COMBOS` as an array, so a block of combos indexes in one gather
RANK_COMBO_ARRAY = np.asarray(cards.RANK_COMBOS, dtype=np.int64)

#: sentinel for a deal whose discards were not modelled (no `keep_discard_dist` supplied)
UNKNOWN_DISCARD = -1


class InfeasibleStratum(Exception):
    """
    No opponent in the keep distribution can coexist with the requested hand.

    Real for degenerate distributions — four aces cannot be dealt opposite a distribution that
    puts all its mass on hands containing aces. Signalled rather than raised as a generic error
    so stratified coverage can skip the cell and say so, instead of crashing or silently
    pretending it sampled one.
    """


@dataclass
class Deal:
    """One sampled pegging deal: the two keeps, and each seat's flush flag."""
    ranks: tuple[tuple[int, ...], tuple[int, ...]]   # indexed by seat
    combos: tuple[int, int]                          # rank-combo index per seat
    flush: tuple[bool, bool]
    #: 169-class of each seat's discard, or UNKNOWN_DISCARD. Carried because those two cards
    #: are blockers (§9.4.2) and because their suitedness is evidence about a flush (§9.4.3).
    discards: tuple[int, int] = (UNKNOWN_DISCARD, UNKNOWN_DISCARD)

    def flush_bucket(self, seat: int) -> int:
        """
        §6.5: a seat's bucket comes from its **own** flush flag, never the opponent's.

        Holding a 4-flush means holding four cards of one suit, which genuinely suppresses an
        opponent flush in it — real evidence, and in our information set. Reading the
        opponent's flag would be the clairvoyant feature §9.4.3 forbids.
        """
        return int(self.flush[seat])


@dataclass
class Decision:
    """A point where the acting seat had a real choice, and what it chose."""
    key: InfoKey
    seat: int
    action: int
    event_index: int      # into `PeggingHand.events`, for the suffix return
    num_options: int
    #: the feature row for the chosen action, when the acting policy can produce one. It has to
    #: be captured *here*, before the play advances the hand, because a feature is a function of
    #: the position and the position is gone by the time the learner sees the return.
    row: object = None


@dataclass
class Episode:
    deal: Deal
    points: tuple[int, int]
    decisions: list[Decision] = field(default_factory=list)
    returns: list[float] = field(default_factory=list)   # aligned with `decisions`
    gos: int = 0
    closed_on_thirty_one: bool = False

    @property
    def differential(self) -> int:
        """Dealer points minus non-dealer points."""
        return self.points[DEALER] - self.points[NON_DEALER]


class DealSampler:
    """
    Draws pegging deals from the priors stage 1 produced (§6.5).

    With `keep_discard_dist` supplied it also draws each seat's **discard**, so a deal carries
    all six of each player's ranks and the four discarded cards block as they should (§9.4.2).
    Without it only the eight kept cards constrain the deal — the pre-milestone-7 behaviour,
    kept for callers that have no joint to hand.
    """

    def __init__(self, keep_dist: np.ndarray, p_flush: np.ndarray = None,
                 regularization: float = 0.0, keep_discard_dist: np.ndarray = None):
        self.keep_dist = np.asarray(keep_dist, dtype=np.float64)
        self.p_flush = (
            np.zeros_like(self.keep_dist) if p_flush is None
            else np.asarray(p_flush, dtype=np.float64)
        )
        self.regularization = regularization

        # inverse-CDF sampling per seat; one searchsorted beats rng.choice over 1820 outcomes
        self._cdf = np.cumsum(self.keep_dist, axis=0)
        self._cdf /= self._cdf[-1]

        # The *agent's* hand may be drawn from a regularized distribution — the union of the
        # prior and a uniform — so that keeps the policy avoids still get sampled (§6.6). The
        # opponent is always drawn from the true prior; see `sample_regularized`.
        uniform = 1.0 / len(self.keep_dist)
        mixed = (1.0 - regularization) * self.keep_dist + regularization * uniform
        self._agent_cdf = np.cumsum(mixed, axis=0)
        self._agent_cdf /= self._agent_cdf[-1]

        self.keep_discard_dist = (
            None if keep_discard_dist is None
            else np.asarray(keep_discard_dist, dtype=np.float64)
        )
        if self.keep_discard_dist is not None:
            rows = self.keep_discard_dist.sum(axis=1, keepdims=True)
            self._discard_cdf = np.cumsum(
                np.divide(self.keep_discard_dist, rows, where=rows > 0,
                          out=np.zeros_like(self.keep_discard_dist)),
                axis=1,
            )

    @property
    def models_discards(self) -> bool:
        return self.keep_discard_dist is not None

    # ------------------------------------------------------------------ drawing

    def _draw_combo(self, seat: int, rng: np.random.Generator,
                    cdf: np.ndarray = None) -> int:
        table = self._cdf if cdf is None else cdf
        return int(np.searchsorted(table[:, seat], rng.random()))

    def _draw_discard(self, seat: int, combo: int, rng: np.random.Generator) -> int:
        """The discard that went with this keep, from the §9.4.2 joint."""
        column = self._discard_cdf[combo, :, seat]
        if column[-1] <= 0:
            # A keep the policy never makes — reachable only through regularization, so it has
            # no conditional discard. Fall back to any discard that could coexist with it.
            feasible = np.nonzero(
                (cards.RANK_COMBO_COUNTS[combo] + pairs.PAIR_CLASS_RANK_COUNTS).max(axis=1)
                <= MAX_PER_RANK
            )[0]
            return int(rng.choice(feasible))
        return int(np.searchsorted(column, rng.random() * column[-1]))

    def _draw_seat(self, seat: int, rng: np.random.Generator,
                   cdf: np.ndarray = None) -> tuple[int, int]:
        combo = self._draw_combo(seat, rng, cdf)
        discard = self._draw_discard(seat, combo, rng) if self.models_discards else UNKNOWN_DISCARD
        return combo, discard

    def _rank_counts(self, combo: int, discard: int) -> np.ndarray:
        """All the known ranks of a hand: the four kept, plus the two discarded if modelled."""
        counts = cards.RANK_COMBO_COUNTS[combo].astype(np.int16)
        if discard != UNKNOWN_DISCARD:
            counts = counts + pairs.PAIR_CLASS_RANK_COUNTS[discard]
        return counts

    def _build(self, combos, discards, rng: np.random.Generator) -> Deal:
        return Deal(
            ranks=tuple(tuple(int(r) for r in cards.RANK_COMBOS[c]) for c in combos),
            combos=tuple(int(c) for c in combos),
            flush=tuple(bool(rng.random() < self.p_flush[c, s]) for s, c in zip(SEATS, combos)),
            discards=tuple(int(d) for d in discards),
        )

    # ------------------------------------------------------------------ sampling

    def sample(self, rng: np.random.Generator, max_attempts: int = 64) -> Deal:
        for _ in range(max_attempts):
            drawn = [self._draw_seat(seat, rng) for seat in SEATS]
            if sum(self._rank_counts(*seat) for seat in drawn).max() <= MAX_PER_RANK:
                return self._build([c for c, _ in drawn], [d for _, d in drawn], rng)
        raise InfeasibleStratum(
            f'could not draw a feasible deal in {max_attempts} attempts; the keep '
            f'distribution is probably degenerate'
        )

    def sample_arrays(self, rng: np.random.Generator, count: int,
                      max_rounds: int = 64) -> tuple:
        """
        `count` deals at once, as the flat arrays the compiled player takes (§10.2).

        The same distribution as `sample`, drawn the same way — inverse CDF per seat, then
        rejection on the five-of-a-rank test — but with the loop over deals moved into numpy.
        `sample` is a Python call per deal costing about fourteen microseconds, which was
        invisible next to interpreted play and is **93% of the run** next to compiled play; this
        is the same arithmetic done once for the whole block.

        Rejection is what makes it worth writing rather than just calling `sample` in a list
        comprehension: only the rows that fail are redrawn, and at these distributions almost
        none do, so the loop below almost always runs once.

        Returns `(dealer_ranks, pone_ranks, flush)` — `(count, 4)`, `(count, 4)` and
        `(count, 2)` — and no `Deal` objects, which is the other half of the saving.
        """
        combos = np.empty((count, 2), dtype=np.int64)
        discards = np.full((count, 2), UNKNOWN_DISCARD, dtype=np.int64)
        todo = np.arange(count)

        for _ in range(max_rounds):
            size = len(todo)
            for seat in SEATS:
                drawn = np.searchsorted(self._cdf[:, seat], rng.random(size))
                combos[todo, seat] = drawn
                if self.models_discards:
                    discards[todo, seat] = self._draw_discards(drawn, seat, rng)

            counts = cards.RANK_COMBO_COUNTS[combos[todo]].sum(axis=1).astype(np.int16)
            if self.models_discards:
                counts += pairs.PAIR_CLASS_RANK_COUNTS[discards[todo]].sum(axis=1)
            todo = todo[counts.max(axis=1) > MAX_PER_RANK]
            if not len(todo):
                break
        else:
            raise InfeasibleStratum(
                f'{len(todo)} of {count} deals stayed infeasible after {max_rounds} rounds; '
                f'the keep distribution is probably degenerate'
            )

        ranks = np.asarray(RANK_COMBO_ARRAY)[combos]              # (count, 2, 4)
        flush = (rng.random((count, 2))
                 < self.p_flush[combos, np.array(SEATS)]).astype(np.int64)
        return (np.ascontiguousarray(ranks[:, DEALER]),
                np.ascontiguousarray(ranks[:, NON_DEALER]), flush)

    def _draw_discards(self, combos: np.ndarray, seat: int,
                       rng: np.random.Generator) -> np.ndarray:
        """`_draw_discard` for a whole column of keeps at once."""
        rows = self._discard_cdf[combos, :, seat]                 # (size, classes)
        totals = rows[:, -1]
        drawn = (rows < rng.random(len(rows))[:, None] * totals[:, None]).sum(axis=1)
        # keeps the policy never makes have no conditional discard; they are reachable only
        # through regularization, so they are rare enough to fall back one at a time
        for index in np.flatnonzero(totals <= 0):
            drawn[index] = self._draw_discard(seat, int(combos[index]), rng)
        return drawn

    def sample_regularized(self, agent_seat: int, rng: np.random.Generator,
                           max_attempts: int = 256) -> Deal:
        """
        A deal whose *agent* hand is regularized and whose *opponent* hand is not.

        `peg_ev[c, s]` is conditioned on holding `c`, so widening the distribution our own hand
        is drawn from changes nothing about what a cell means — it only changes how often each
        cell is visited, which is the point: without it the keeps the policy avoids get no data,
        and those are exactly the keeps the pegging term exists to argue against.

        The opponent stays on the true prior. Widening *both* would measure each cell against an
        opponent nobody would hold, and would quietly bias every cell rather than just
        re-weighting which ones are filled.
        """
        for _ in range(max_attempts):
            agent = self._draw_seat(agent_seat, rng, self._agent_cdf)
            opponent = self._draw_seat(1 - agent_seat, rng)
            if (self._rank_counts(*agent) + self._rank_counts(*opponent)).max() <= MAX_PER_RANK:
                combos, discards = [0, 0], [UNKNOWN_DISCARD, UNKNOWN_DISCARD]
                combos[agent_seat], discards[agent_seat] = agent
                combos[1 - agent_seat], discards[1 - agent_seat] = opponent
                return self._build(combos, discards, rng)
        raise InfeasibleStratum(
            f'could not draw a feasible regularized deal for seat {agent_seat} in '
            f'{max_attempts} attempts'
        )


def play_episode(policies, deal: Deal, rng: np.random.Generator,
                 track_history: bool = False) -> Episode:
    """
    Play one pegging hand out.

    Args:
        policies: one policy for self-play, or a pair indexed by seat for a head-to-head.
            Self-play shares a single table across both seats, which is sound because the seat
            is part of the information-set key.

    Only points with more than one distinct legal rank are recorded: a forced play carries no
    decision and would only dilute the action values.

    `track_history` keeps the full play record on the hand, which §6.8.1a's inference features
    read. It is off by default because it costs about a third of the time to play a hand and the
    tabular policy has no use for it — but a feature-based policy that asks about the cards
    already shown gets **zeros** without it, silently, which is worse than being slow.
    """
    by_seat = policies if isinstance(policies, (tuple, list)) else (policies, policies)
    hand = pegging.PeggingHand(
        dealer_ranks=list(deal.ranks[DEALER]),
        non_dealer_ranks=list(deal.ranks[NON_DEALER]),
        track_history=track_history,
    )

    decisions: list[Decision] = []
    while not hand.is_done:
        legal = hand.legal_plays()
        seat = hand.to_act
        if len(legal) > 1:
            key = info_key(hand, deal.flush_bucket(seat))
            acting = by_seat[seat]
            action = acting.sample(key, hand, legal, rng)
            # a general hook rather than knowledge of any model: a policy that has features
            # hands one over, and one that does not returns nothing
            featurize = getattr(acting, 'featurize', None)
            row = featurize(key, hand, legal, action) if featurize is not None else None
            decisions.append(Decision(key, seat, action, len(hand.events), len(legal), row))
        else:
            action = legal[0]
        hand.play(action)

    return Episode(
        deal=deal,
        points=tuple(hand.points),
        decisions=decisions,
        returns=suffix_differentials(hand, decisions),
        gos=sum(1 for event in hand.events if event.reason is PegReason.GO),
        closed_on_thirty_one=hand.closed_on_thirty_one,
    )


def play_episodes(policies, deals, rngs, track_history: bool = False) -> list:
    """
    Play many hands in lockstep, asking the policy about all of them at once (§10.5).

    Vectorizing *within* a decision has failed repeatedly in this project — three or four cards
    and thirteen ranks are sizes where numpy loses to the interpreter. This vectorizes **across**
    hands instead, which is where the arrays are large: a thousand hands taking their first
    decision together give the model a thousand-row forward pass rather than a thousand
    three-row ones, measured at nineteen times faster per row.

    The hands desynchronize immediately — different lengths, gos, resets — so each tick advances
    every hand that is still live by exactly one *decision*, playing through forced moves on the
    way. A hand that has finished simply drops out.

    `rngs` may be one generator shared by every hand, or one per hand. Per-hand generators make a
    batch produce *exactly* what the same deals would have produced one at a time, which is how
    the equivalence is tested; a shared generator is what training uses, because constructing
    five hundred generators a block costs more than the batching saves.
    """
    shared = rngs if isinstance(rngs, np.random.Generator) else None
    by_seat = policies if isinstance(policies, (tuple, list)) else (policies, policies)
    # A policy that cannot answer in bulk gains nothing here and pays for the bookkeeping — a
    # tabular table is dict lookups, which do not vectorize, and batching made it 36% *slower*.
    if not any(hasattr(policy, 'batch_action_values') for policy in by_seat):
        if shared is not None:
            return [play_episode(policies, deal, shared, track_history) for deal in deals]
        return [play_episode(policies, deal, rng, track_history)
                for deal, rng in zip(deals, rngs)]

    hands = [pegging.PeggingHand(dealer_ranks=list(deal.ranks[DEALER]),
                                 non_dealer_ranks=list(deal.ranks[NON_DEALER]),
                                 track_history=track_history) for deal in deals]
    decisions = [[] for _ in deals]
    live = list(range(len(deals)))

    while live:
        pending, still = [], []
        for index in live:
            hand = hands[index]
            # play through anything forced; it carries no decision to record (§6.2)
            while not hand.is_done:
                legal = hand.legal_plays()
                if len(legal) > 1:
                    break
                hand.play(legal[0])
            if hand.is_done:
                continue
            seat = hand.to_act
            key = info_key(hand, deals[index].flush_bucket(seat))
            pending.append((key, hand, hand.legal_plays()))
            still.append((index, seat, key))

        if not pending:
            break

        # one query for the whole batch
        by_policy: dict = {}
        for slot, (index, seat, _) in enumerate(still):
            by_policy.setdefault(id(by_seat[seat]), (by_seat[seat], []))[1].append(slot)
        values, feature_rows = [None] * len(pending), [None] * len(pending)
        for policy, slots in by_policy.values():
            batched = getattr(policy, 'batch_action_values', None)
            picked = [pending[slot] for slot in slots]
            if batched is not None:
                for slot, (answer, rows) in zip(slots, batched(picked)):
                    values[slot], feature_rows[slot] = answer, rows
            else:
                for slot, (key, hand, legal) in zip(slots, picked):
                    values[slot] = policy.action_values(key, hand, legal)

        for slot, (index, seat, key) in enumerate(still):
            hand = hands[index]
            legal = pending[slot][2]
            policy = by_seat[seat]
            weights = np.exp((values[slot] - values[slot].max()) * policy.temperature)
            weights = weights / weights.sum()
            target = (shared if shared is not None else rngs[index]).random()
            cumulative = 0.0
            action = legal[-1]
            for option, weight in zip(legal, weights):
                cumulative += weight
                if target < cumulative:
                    action = option
                    break
            # sliced out of the batch rather than recomputed; rebuilding it here is what
            # made the first version of this no faster than the serial player
            block = feature_rows[slot]
            row = None if block is None else block[list(legal).index(action)]
            decisions[index].append(
                Decision(key, seat, action, len(hand.events), len(legal), row))
            hand.play(action)
        live = [index for index in live if not hands[index].is_done]

    return [
        Episode(deal=deals[index], points=tuple(hands[index].points),
                decisions=decisions[index],
                returns=suffix_differentials(hands[index], decisions[index]),
                gos=sum(1 for event in hands[index].events
                        if event.reason is PegReason.GO),
                closed_on_thirty_one=hands[index].closed_on_thirty_one)
        for index in range(len(deals))
    ]


def suffix_differentials(hand: pegging.PeggingHand, decisions: list[Decision]) -> list[float]:
    """
    The return for each decision: points I score from here to the end of the hand, minus
    points they score (§6.4).

    A decision's `event_index` is recorded *before* its play, so the immediate score of the
    card played is inside its own return — which is the point, since that is most of what the
    choice controls.
    """
    if not decisions:
        return []

    # suffix sums of per-seat points over the event log
    totals = np.zeros((len(hand.events) + 1, 2), dtype=np.float64)
    for index in range(len(hand.events) - 1, -1, -1):
        event = hand.events[index]
        totals[index] = totals[index + 1]
        totals[index, event.seat] += event.points

    return [
        float(totals[decision.event_index, decision.seat]
              - totals[decision.event_index, 1 - decision.seat])
        for decision in decisions
    ]

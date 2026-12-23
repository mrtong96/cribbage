"""
The pegging information-set abstraction and the policies over it (DESIGN.md §6.3, §6.4).

§6.1 is the reason this is a learner and not a table: version_2 counted ~542M dealer decision
nodes and stopped. The key below keeps what scoring depends on and drops the play history,
which is the abstraction §9.4.4 identifies as the largest strength loss in the design and the
first thing to revisit.

`info_key` is deliberately the only place the abstraction is defined, so §6.8's ablation can
swap it without touching the learner. Heuristics are likewise a named family rather than a
single function — see HEURISTICS.

Every policy here implements the same three methods. `distribution` is the one that is easy to
forget and the one §6.7's best response depends on: it has to weight the opponent's *possible*
answers, not just ask which single card they would play, so a policy that only exposes `sample`
and `best` cannot be evaluated for exploitability at all. `hand` is duck-typed — the search
passes a lightweight view carrying only `count` and `pile`, since it has no concrete opponent
hand to offer.
"""
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import functools
import hashlib
import math
from pathlib import Path

import numpy as np

from version_3.src.core import cards, pegging

NUM_RANKS = cards.NUM_RANKS

#: how much of the current pile the key keeps. Enough for every scoring rule except a run of
#: 5+ inside one count, which is rare and costs only the extra run points, never legality.
PILE_TAIL = 4

#: counts that hand the opponent a 15 or a 31 to any of the sixteen 10-value cards. Leaving
#: one of these is the single most-punished thing in pegging heuristics.
DANGER_COUNTS = (5, 21)


@dataclass(frozen=True)
class InfoKey:
    """What the acting player knows, under §6.3's abstraction."""
    seat: int
    count: int
    own_ranks: tuple[int, ...]
    pile_tail: tuple[int, ...]
    opp_cards_left: int
    opp_said_go: bool
    flush_bucket: int


def info_key(hand: pegging.PeggingHand, flush_bucket: int = 0) -> InfoKey:
    """
    The acting seat's information set.

    `flush_bucket` is §9.4.3's signal, and §6.5 settles what may go in it: it is derived from
    the acting player's **own** flush status, never the opponent's. Reading the opponent's
    actual flush would be a clairvoyant feature — it would look excellent in training and make
    δ₂ meaningless.
    """
    seat = hand.to_act
    other = 1 - seat
    return InfoKey(
        seat=seat,
        count=hand.count,
        own_ranks=tuple(sorted(hand.hands[seat])),
        pile_tail=tuple(hand.pile[-PILE_TAIL:]),
        opp_cards_left=len(hand.hands[other]),
        opp_said_go=hand.said_go(other),
        flush_bucket=flush_bucket,
    )


def flush_bucket_of(own_cards) -> int:
    """
    §9.4.3's flush signal, from a real hand of suited cards.

    Training draws this from `DealSampler`, which has no suits and reads it from `p_flush`;
    serving has the four actual cards and simply looks. The two arrive by different routes, so
    the *derivation* lives here once rather than in each caller.
    """
    return int(len({int(card) >> 4 for card in own_cards}) == 1)


def serving_key(hand: pegging.PeggingHand, own_cards) -> InfoKey:
    """
    The information set for a player holding real cards.

    Everything that consults a trained policy during play must come through here. This module's
    contract is that `info_key` is the only definition of the abstraction, and the serving paths
    used to hand-roll it instead — the same seven fields written out twice, in `baselines/bots`
    and again in `gui/review`. Nothing was wrong with either copy, but §6.8 and milestone 12
    both plan to *widen* the information set, and a copy that is not updated does not fail: the
    bot would simply play from one abstraction while the trainer advised from another, and the
    δ₂ measured against it would quietly stop meaning anything.
    """
    return info_key(hand, flush_bucket_of(own_cards))


# --------------------------------------------------------------------------------------
# the heuristic family (§6.4's fallback, and §11's baseline opponent)
# --------------------------------------------------------------------------------------

HEURISTIC_NOTES = """
Refinements worth trying, written down so iteration starts from cribbage knowledge rather than
from scratch. None is implemented; each would be a new entry in HEURISTICS.

1. Safe counts, not just danger counts. The opponent reaches 15 on the count alone from 5..14
   and 31 from 21..30. Between them, at 15..20, no single card scores on the count at all. 20
   is the top of that band and the highest count from which 31 is unreachable — it would need
   an 11 — which makes it about the best count in the game to hand over. `simple` penalizes
   the two danger counts but does not reward this band at all.

2. Graded go pressure. Above ~26 the opponent needs a small card to answer, and the odds of
   winning the go swing further your way the closer to 31 you get. `simple` applies one flat
   bonus above 26 where a gradient would be closer to the truth.

3. Follow-up potential on the lead. A lead is worth more when your remaining cards answer the
   likely replies. `simple` scores the lead card alone and ignores the hand behind it. Three
   kinds of follow-up are worth counting:

   Pair Royal (3 of a kind). Leading with any paired card is better if your opponent plays a pair,
   then you can respond with a Pair Royal to come ahead in pegging.

   *Fifteens.* After leading value v the common replies are a 10-card (count v+10) or a pair
   (count 2v), so a remaining card worth 5-v or 15-2v turns that reply into a 15. For v=3
   that is a 2 or a 9 — which is why leading a 3 is stronger from a hand holding either than
   the bare card suggests.

   *Runs.* If you lead rank r and hold rank r', any reply that completes a gapless triple
   with them scores you a run of 3. The chances depend on the spacing: |r - r'| = 1 gives two
   completing replies (either end of the triple, e.g. lead 4 holding 5 runs on a 3 or a 6),
   while |r - r'| = 2 gives one (the middle, e.g. lead 4 holding 6 runs on a 5). So adjacency
   is worth roughly twice a gap of 2, and both beat holding nothing within reach. This is the
   same "next to each other or within a gap of 2" signal §6.8.1 lists as a candidate feature,
   which makes it a natural thing to share between the heuristic and the learned policy.

   All are opportunities the opponent will decline when they can — but they often cannot,
   and they will walk into one anyway while taking a pair or a 15 of their own.

4. Blockers. Every risk `simple` prices uses a fixed assumption about the deck — "sixteen
   cards punish leaving 5" — when the number actually left is known to the player. Sixteen
   10-cards exist, but subtract the ones in your own hand and the ones already played and the
   real figure may be nine. The same correction applies to pair-back risk (how many of that
   rank remain) and to run completion (how many of the completing ranks remain). Holding
   three 5s yourself makes leaving a count of 10 far safer than the constant suggests.

   This is the same idea stage 1 already applies properly to discards: §5.2 reweights the
   opponent's range by the cards we hold, via the blocker machinery in `core/pairs.py`. The
   pegging heuristics ignore it entirely, which is the largest single thing wrong with them.

   It is information-set-legal — your own cards and the played cards are both things you
   know. But note the asymmetry it creates: a heuristic that counts the *whole* play history
   sees more than §6.3's key does, since the key keeps only the current pile tail. That makes
   blocker-aware heuristics a fair comparison target but not an apples-to-apples one, and it
   is another argument for widening the information set (§9.4.4).
"""


def preferences_greedy(hand: pegging.PeggingHand, legal: list[int]) -> np.ndarray:
    """Take the most immediate points and nothing else. The floor for the family."""
    return np.array(
        [pegging.score_play(hand.pile + [rank], hand.count + int(cards.VALUES[rank]))
         for rank in legal],
        dtype=np.float64,
    )


def preferences_simple(hand: pegging.PeggingHand, legal: list[int]) -> np.ndarray:
    """
    Immediate points, the two danger counts, and a couple of lead preferences.

    Deliberately crude, and known to be crude: see HEURISTIC_NOTES for the refinements it
    omits. Good enough to serve as a prior and a baseline, which is all it is for now.
    """
    preferences = np.zeros(len(legal), dtype=np.float64)

    for i, rank in enumerate(legal):
        value = int(cards.VALUES[rank])
        after = hand.count + value

        # take the points on the table
        preferences[i] += pegging.score_play(hand.pile + [rank], after)

        if after == pegging.MAX_COUNT:
            preferences[i] += 0.5          # 31 also denies the opponent the go
        elif after in DANGER_COUNTS:
            preferences[i] -= 1.5          # sixteen cards punish this
        elif after > 26:
            preferences[i] += 0.4          # hard for the opponent to answer

        if hand.count == 0:
            # leading: low is safe, and a 5 is the worst lead in the game
            preferences[i] += 0.25 if value <= 4 else 0.0
            if rank == cards.RANKS.index('5'):
                preferences[i] -= 1.0
        else:
            # keep small cards back; they are what lets you keep playing near 31
            preferences[i] += 0.05 * (value - 5) / 5.0

    return preferences


Preferences = Callable[[pegging.PeggingHand, list[int]], np.ndarray]

#: The heuristic family, registered by name.
#:
#: Kept as a family rather than one function because the open question is how close a
#: hand-written approximation can get to the learned policy — a hand-designed extreme of the
#: model ladder in §6.8.2. Registering them means §11's bot ladder and §6.8's bake-off compare
#: them on one axis, so that question is settled by measurement rather than by argument.
HEURISTICS: dict[str, Preferences] = {
    'greedy': preferences_greedy,
    'simple': preferences_simple,
}

DEFAULT_HEURISTIC = 'simple'


@functools.lru_cache(maxsize=1 << 16)
def _preferences_cached(which: str, count: int, pile: tuple, legal: tuple) -> np.ndarray:
    """
    The heuristics depend on the count, the pile and the legal plays — and nothing else.

    That is worth memoizing because the prior is consulted on *every* read of a tabular action
    value, not once per key: `action_values` blends it in rather than storing it, so that
    reading a value cannot mutate the policy. Recomputing it each time made training 16% slower
    until this cache went in.

    Returns a read-only array, since callers must not scribble on a shared cache entry.
    """
    values = HEURISTICS[which](_PriorHand(count, list(pile)), list(legal))
    values.flags.writeable = False
    return values


class _PriorHand:
    """The two attributes the heuristics read off a hand, so the cache key can be small."""

    __slots__ = ('count', 'pile')

    def __init__(self, count: int, pile: list):
        self.count = count
        self.pile = pile


def heuristic_preferences(hand: pegging.PeggingHand, legal: list[int],
                          which: str = DEFAULT_HEURISTIC) -> np.ndarray:
    """
    A hand-written pegging policy, scored in rough point units.

    Two jobs: the prior for unvisited keys, so early self-play is not pure noise (§6.4); and
    the pegging half of baseline bots (a) and (b) in §11's ladder.
    """
    return _preferences_cached(which, hand.count, tuple(hand.pile), tuple(legal))


# --------------------------------------------------------------------------------------
# policies
# --------------------------------------------------------------------------------------

@runtime_checkable
class Policy(Protocol):
    """
    What it takes to *play*. Every pegging strategy implements this.

    Deliberately small, because it is the only thing the game loop needs: given an information
    set and the legal ranks, produce a distribution, a sample from it, or the argmax.
    """

    def distribution(self, key, hand, legal: list[int]) -> np.ndarray:
        """A probability over `legal`, in that order."""

    def sample(self, key, hand, legal: list[int], rng) -> int:
        """A rank drawn from `distribution`."""

    def best(self, key, hand, legal: list[int]) -> int:
        """The rank this strategy most prefers."""


def batch_action_values(policy, items) -> list:
    """
    Action values for many decisions at once.

    `items` is a sequence of `(key, hand, legal)`. The default is a loop, which is what a tabular
    policy is stuck with — a dict lookup does not vectorize. A feature-based policy overrides
    this with one stacked forward pass, which is where the win is: measured, a linear model
    evaluates 5,000 rows at 0.008 us each against 0.149 us in threes, nineteen times faster, and
    a feature-based policy spends 85-89% of an episode inside the model.
    """
    batched = getattr(policy, 'batch_action_values', None)
    if batched is not None:
        return [values for values, _ in batched(items)]
    return [policy.action_values(key, hand, legal) for key, hand, legal in items]


@runtime_checkable
class ValuedPolicy(Protocol):
    """
    A policy that can also *price* its options, which is what analysis needs.

    Separate from `Policy` on purpose, and the separation is about honesty rather than
    taxonomy. `action_values` must be in **points of pegging differential** — the same units
    §12.2 sums regrets in. A heuristic's preference scores rank its options perfectly well but
    are not points, so exposing them here would produce a review stating "this cost you 1.4
    points" from a number that is not points at all. The heuristics therefore implement `Policy`
    and not this, and the trainer declines to review them rather than inventing a scale.

    `support` is how many observations stand behind each value, so §12.3 can refuse to call a
    difference an error when it is smaller than the noise in it. A policy whose values are not
    sampled — an exact solve, say — reports infinity, which makes that test vacuous rather than
    wrong.
    """

    def action_values(self, key, hand, legal: list[int]) -> np.ndarray:
        """Mean return for each legal rank, in points of pegging differential."""

    def support(self, key, legal: list[int]) -> np.ndarray:
        """Observations behind each value in `action_values`."""


@dataclass
class TabularPolicy:
    """
    Every-visit Monte-Carlo action values over `InfoKey`, with a heuristic prior (§6.4).

    A new key starts at the heuristic's estimate with `prior_strength` pseudo-observations, so
    the policy is never undefined and early episodes start from something sane rather than
    from noise. Data then pulls it away at the usual 1/n rate.

    The softmax mirrors stage 1's, so both stages anneal the same way and share §4.2's
    diagnostic vocabulary.
    """
    temperature: float = 1.0
    prior_strength: float = 5.0
    heuristic: str = DEFAULT_HEURISTIC
    #: an optional trained model to use as the prior instead of `heuristic`.
    #:
    #: The table's prior is what it believes about a cell before any data arrives, and 44% of
    #: real decisions land on a cell that never gets any (§12.3). So the prior is not a detail
    #: of early training, it is most of what a finished table says. Fitted against a converged
    #: table's own action values, `simple` explains 27.6% of their variance and an MLP on the
    #: same features explains 94.7% — so a generalizing model is a far better opening estimate
    #: than the hand-written one, and this is where it goes.
    prior_model: object = None
    totals: dict = field(default_factory=dict)   # key -> (13,) summed returns
    counts: dict = field(default_factory=dict)   # key -> (13,) visit counts

    def __len__(self) -> int:
        return len(self.totals)

    def _ensure(self, key: InfoKey) -> None:
        """Make room for real observations. The prior is *not* stored — see `action_values`."""
        if key not in self.totals:
            self.totals[key] = np.zeros(NUM_RANKS, dtype=np.float64)
            self.counts[key] = np.zeros(NUM_RANKS, dtype=np.float64)

    def action_values(self, key: InfoKey, hand: pegging.PeggingHand,
                      legal: list[int]) -> np.ndarray:
        """
        Mean return for each legal rank, in points of pegging differential.

        The heuristic prior is blended in **on read** rather than written into the table as
        pseudo-observations. The arithmetic is identical — `(totals + prior*strength) /
        (counts + strength)` is what a seeded running mean converges to — but reading no longer
        *writes*.

        That mattered: §6.7's best-response search touches enormous numbers of information sets,
        so evaluating δ₂ on a single hand used to insert 192,596 keys into the policy it was
        measuring, a 48% increase. A referee must not mutate what it judges, a saved policy must
        not carry keys it never learned from, and repeated evaluations must be independent.
        """
        return np.asarray(self._values(key, hand, legal), dtype=np.float64)

    def _values(self, key: InfoKey, hand: pegging.PeggingHand, legal: list[int]) -> list:
        """
        The same blend, as a python list.

        Two to four legal plays, so the fancy-indexing and three temporary arrays the numpy
        version allocated cost more than the arithmetic they perform — the same lesson the
        softmax taught one line below. Everything on the hot path takes this route; the public
        `action_values` wraps it for callers that want an array.
        """
        if self.prior_model is None:
            prior = heuristic_preferences(hand, legal, self.heuristic)
        else:
            prior = self.prior_model.action_values(key, hand, legal)

        stored = self.totals.get(key)
        if stored is None:
            return prior.tolist() if hasattr(prior, 'tolist') else list(prior)

        counts = self.counts[key]
        strength = self.prior_strength
        return [(stored[rank] + prior[index] * strength) / (counts[rank] + strength)
                for index, rank in enumerate(legal)]

    def distribution(self, key: InfoKey, hand: pegging.PeggingHand,
                     legal: list[int]) -> np.ndarray:
        return np.asarray(self._softmax(self._values(key, hand, legal)))

    def _softmax(self, values) -> list:
        """
        The softmax, in python.

        A decision has two to four legal plays, and at that size numpy loses badly to the
        interpreter: `np.exp`-based softmax over three elements costs 2.15 us against 0.36 us
        here. This runs once per decision of every training episode, so it is squarely on the
        hot path.
        """
        temperature = self.temperature
        top = max(values)
        weights = [math.exp((value - top) * temperature) for value in values]
        total = sum(weights)
        return [weight / total for weight in weights]

    def sample(self, key: InfoKey, hand: pegging.PeggingHand, legal: list[int],
               rng: np.random.Generator) -> int:
        # inverse-CDF rather than `rng.choice(p=...)`, which carries a lot of validation
        # overhead for what is at most four options — and walked in python for the same reason
        # `_softmax` is: `np.cumsum` plus `searchsorted` costs 1.06 us against 0.11 us.
        weights = self._softmax(self._values(key, hand, legal))
        target = rng.random()
        cumulative = 0.0
        for index, weight in enumerate(weights):
            cumulative += weight
            if target < cumulative:
                return int(legal[index])
        return int(legal[-1])

    def best(self, key: InfoKey, hand: pegging.PeggingHand, legal: list[int]) -> int:
        values = self._values(key, hand, legal)
        return int(legal[values.index(max(values))])

    def support(self, key: InfoKey, legal: list[int]) -> np.ndarray:
        """
        **Real** observations behind each value, with the prior's pseudo-counts removed.

        `_ensure` seeds a new key with `prior_strength` pseudo-observations so the policy is
        never undefined, and those sit in `counts` alongside genuine visits. Reporting the raw
        count as support tells an analysis that an untouched key rests on five observations when
        it rests on none — its value *is* the heuristic prior. That flatters exactly the cells
        that deserve the least confidence.
        """
        counts = self.counts.get(key)
        if counts is None:
            return np.zeros(len(legal))
        # the table holds only real observations; the prior is blended on read, not stored
        return np.asarray(counts, dtype=float)[legal]

    def update(self, key: InfoKey, action: int, value: float) -> None:
        self._ensure(key)
        self.totals[key][action] += value
        self.counts[key][action] += 1.0


@dataclass
class HeuristicPolicy:
    """One member of the heuristic family, with no learning. §11's pegging baseline."""
    heuristic: str = DEFAULT_HEURISTIC

    def distribution(self, key, hand, legal: list[int]) -> np.ndarray:
        """One-hot on the preferred play: this policy is deterministic."""
        weights = np.zeros(len(legal), dtype=np.float64)
        weights[int(np.argmax(heuristic_preferences(hand, legal, self.heuristic)))] = 1.0
        return weights

    def sample(self, key, hand, legal: list[int], rng: np.random.Generator) -> int:
        return self.best(key, hand, legal)

    def best(self, key, hand, legal: list[int]) -> int:
        return int(legal[int(np.argmax(heuristic_preferences(hand, legal, self.heuristic)))])


class RandomPolicy:
    """Uniform over legal plays. §11's bot (c), and the floor everything must beat."""

    def distribution(self, key, hand, legal: list[int]) -> np.ndarray:
        return np.full(len(legal), 1.0 / len(legal), dtype=np.float64)

    def sample(self, key, hand, legal: list[int], rng: np.random.Generator) -> int:
        return int(rng.choice(legal))

    def best(self, key, hand, legal: list[int]) -> int:
        return int(legal[0])


# --------------------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------------------

#: An `InfoKey` packed into one int64. Fields, low bits first:
#:   seat 1, count 5, own_ranks 4x4, pile_tail 4x4, opp_cards_left 3, opp_said_go 1, flush 4
#: 46 bits used. A rank is 0..12 and 15 marks an absent slot, which is why nibbles are used
#: rather than a tighter packing.
#:
#: This exists so a trained policy can be stored as arrays instead of pickled objects — 404k
#: information sets is 86 MB of pickle, and reloading it costs seconds. It is also the encoding
#: §10.5 identifies as the shared prerequisite for a batched stepper, a numba kernel and
#: shared-memory workers, so the persistence work is not spent twice.
EMPTY_SLOT = 15
KEY_SLOTS = 4


def _pack_ranks(ranks: tuple[int, ...]) -> int:
    if len(ranks) > KEY_SLOTS:
        raise ValueError(f'{ranks} does not fit in {KEY_SLOTS} slots')
    packed = 0
    for slot in range(KEY_SLOTS):
        value = ranks[slot] if slot < len(ranks) else EMPTY_SLOT
        packed |= int(value) << (slot * 4)
    return packed


def _unpack_ranks(packed: int) -> tuple[int, ...]:
    out = []
    for slot in range(KEY_SLOTS):
        value = (packed >> (slot * 4)) & 0xF
        if value != EMPTY_SLOT:
            out.append(value)
    return tuple(out)


def encode_key(key: InfoKey) -> int:
    return (
        (key.seat & 0x1)
        | (key.count & 0x1F) << 1
        | _pack_ranks(key.own_ranks) << 6
        | _pack_ranks(key.pile_tail) << 22
        | (key.opp_cards_left & 0x7) << 38
        | (int(key.opp_said_go) & 0x1) << 41
        | (key.flush_bucket & 0xF) << 42
    )


def decode_key(packed: int) -> InfoKey:
    packed = int(packed)
    return InfoKey(
        seat=packed & 0x1,
        count=(packed >> 1) & 0x1F,
        own_ranks=_unpack_ranks((packed >> 6) & 0xFFFF),
        pile_tail=_unpack_ranks((packed >> 22) & 0xFFFF),
        opp_cards_left=(packed >> 38) & 0x7,
        opp_said_go=bool((packed >> 41) & 0x1),
        flush_bucket=(packed >> 42) & 0xF,
    )


CACHE_NAME = 'peg_policy.npz'


def save_policy(policy: TabularPolicy, path) -> None:
    """Store a trained policy as three arrays rather than a pickled dict of objects."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(policy.totals)
    np.savez_compressed(
        path,
        keys=np.array([encode_key(key) for key in keys], dtype=np.int64),
        totals=np.stack([policy.totals[key] for key in keys]).astype(np.float32),
        counts=np.stack([policy.counts[key] for key in keys]).astype(np.float32),
        temperature=np.array(policy.temperature),
        prior_strength=np.array(policy.prior_strength),
        heuristic=np.array(policy.heuristic),
    )


def load_policy(path) -> TabularPolicy:
    with np.load(path, allow_pickle=False) as data:
        policy = TabularPolicy(
            temperature=float(data['temperature']),
            prior_strength=float(data['prior_strength']),
            heuristic=str(data['heuristic']),
        )
        totals, counts = data['totals'], data['counts']
        for index, packed in enumerate(data['keys']):
            key = decode_key(packed)
            policy.totals[key] = totals[index].astype(np.float64)
            policy.counts[key] = counts[index].astype(np.float64)
    return policy


def policy_fingerprint(policy: TabularPolicy) -> str:
    """A content hash of what the policy actually decides, for §11.5's log header."""
    digest = hashlib.sha256()
    for key in sorted(policy.totals, key=encode_key):
        digest.update(np.int64(encode_key(key)).tobytes())
        digest.update(np.ascontiguousarray(policy.totals[key], dtype=np.float32).tobytes())
        digest.update(np.ascontiguousarray(policy.counts[key], dtype=np.float32).tobytes())
    return digest.hexdigest()[:16]

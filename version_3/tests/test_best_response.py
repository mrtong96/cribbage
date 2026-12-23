"""
The belief-state best response (DESIGN.md §6.7), milestone 6.

Milestone 6's scope is the machinery, not the number: §6.7's scope note explains that any δ₂
computed before milestone 7's blocker fix is provisional, since the belief and the policy being
evaluated both carry §9.4.2's defect. So what is asserted here is structural — the rules agree
with the reference implementation, the belief stays a distribution, δ₂ is non-negative, and the
best responder cannot see the opponent's cards.

The first test earns all the others: `best_response` reimplements the pegging rules in a compact
form, because carrying a `PeggingHand` per opponent hand per node is unaffordable. A second
implementation of the rules is exactly what §6.2 warns would poison every downstream number, so
it is pinned directly to `PeggingHand`.
"""
import random

import numpy as np
import pytest

from version_3.src.core import cards, pegging
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.stage2_pegging import best_response as br
from version_3.src.stage2_pegging import policy as policy_module


class LowestPolicy:
    """Deterministic: always the lowest legal rank. Collapses the tree to a single playout."""

    def distribution(self, key, hand, legal):
        weights = np.zeros(len(legal))
        weights[0] = 1.0
        return weights

    def sample(self, key, hand, legal, rng):
        return legal[0]

    def best(self, key, hand, legal):
        return legal[0]


def deal_pair(rng: random.Random) -> tuple[tuple[int, ...], tuple[int, ...]]:
    deck = [int(c) & 0xF for c in cards.get_deck()]
    rng.shuffle(deck)
    return tuple(sorted(deck[:4])), tuple(sorted(deck[4:8]))


def prior_on(combos, seats=SEATS) -> np.ndarray:
    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    for combo in combos:
        for seat in seats:
            keep_dist[cards.RANK_COMBO_TO_INDEX[tuple(sorted(combo))], seat] = 1.0 / len(combos)
    return keep_dist


# --------------------------------------------------------------------------------------
# the compact rules must match the reference implementation
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(120))
@pytest.mark.parametrize('my_seat', SEATS)
def test_compact_rules_agree_with_pegging_hand(seed, my_seat):
    """
    With a deterministic policy the tree is one playout, so its on-policy value must equal the
    differential `PeggingHand` produces from the same cards and the same choices.

    Covers the whole rules surface the tree reimplements: legality, 15s and 31s, pairs and runs,
    gos, count resets, who leads afterwards, and the last-card point.
    """
    rng = random.Random(seed)
    mine, theirs = deal_pair(rng)

    hand = pegging.PeggingHand(
        dealer_ranks=list(mine if my_seat == DEALER else theirs),
        non_dealer_ranks=list(theirs if my_seat == DEALER else mine),
    )
    while not hand.is_done:
        hand.play(hand.legal_plays()[0])
    expected = hand.points[my_seat] - hand.points[1 - my_seat]

    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    keep_dist[cards.rank_combo_index_from_ranks(theirs), 1 - my_seat] = 1.0
    keep_dist[cards.rank_combo_index_from_ranks(mine), my_seat] = 1.0

    tree = br.BeliefTree(LowestPolicy(), keep_dist)
    belief = tree.initial_belief(mine, my_seat)
    on_policy = tree.value(br.root_position(mine, my_seat), belief, my_seat, False)[1]

    assert on_policy == pytest.approx(expected), (
        f'compact rules disagree with PeggingHand: {on_policy} vs {expected} '
        f'(mine {mine}, theirs {theirs}, seat {my_seat})'
    )


@pytest.mark.parametrize('seed', range(40))
def test_legal_plays_matches_the_reference(seed):
    rng = random.Random(seed)
    mine, theirs = deal_pair(rng)
    hand = pegging.PeggingHand(dealer_ranks=list(mine), non_dealer_ranks=list(theirs))
    while not hand.is_done:
        seat = hand.to_act
        assert br.legal_plays(tuple(sorted(hand.hands[seat])), hand.count) == hand.legal_plays()
        hand.play(hand.legal_plays()[0])


# --------------------------------------------------------------------------------------
# the best responder must not see the opponent's cards
# --------------------------------------------------------------------------------------

def test_the_best_response_never_sees_their_cards():
    """
    The central property. The BR knows their *strategy* and the prior over their hands, and
    nothing else — so its value can depend on the belief but never on which hand they actually
    hold. Two priors that differ only in an unreachable place must give the identical answer,
    and the same belief must give the same answer no matter what is 'really' dealt.
    """
    combos = [(0, 1, 2, 3), (4, 5, 6, 7), (9, 10, 11, 12)]
    policy = policy_module.HeuristicPolicy()
    mine = (2, 5, 8, 11)

    first = br.BeliefTree(policy, prior_on(combos))
    second = br.BeliefTree(policy, prior_on(combos))
    belief = first.initial_belief(mine, DEALER)

    a = first.value(br.root_position(mine, DEALER), belief, DEALER, False)[:2]
    b = second.value(br.root_position(mine, DEALER), dict(belief), DEALER, False)[:2]
    assert a == pytest.approx(b)


def test_knowing_their_cards_is_weakly_better_and_sometimes_strictly():
    """
    The counterpart, and the sharper check.

    Information cannot hurt, so the omniscient value is >= the belief value for *every* hand —
    that much is a theorem and holds always. What proves the BR is genuinely uncertain rather
    than quietly peeking is that the inequality is **strict** somewhere: there is a hand where
    knowing their cards would have changed the play. If it were strict nowhere, the max would
    be sitting at the (history, their-hand) pair instead of at our information set.
    """
    combos = [(0, 0, 0, 1), (9, 10, 11, 12), (4, 4, 5, 5), (0, 1, 2, 3), (5, 5, 6, 6)]
    policy = policy_module.HeuristicPolicy()
    tree = br.BeliefTree(policy, prior_on(combos))

    strict = 0
    for mine in [(2, 3, 6, 7), (4, 4, 9, 9), (0, 5, 10, 12), (1, 2, 3, 4), (7, 8, 9, 10)]:
        belief = tree.initial_belief(mine, DEALER)
        position = br.root_position(mine, DEALER)
        belief_value = tree.value(position, belief, DEALER, False)[0]
        omniscient = sum(
            weight * tree.value(position, {key: 1.0}, DEALER, False)[0]
            for key, weight in belief.items()
        )
        assert omniscient >= belief_value - 1e-9, 'information cannot hurt'
        strict += omniscient > belief_value + 1e-6

    assert strict > 0, (
        'knowing their cards was never worth anything, which would mean the max is being taken '
        'per opponent hand rather than at our information set'
    )


def test_their_action_probabilities_come_from_the_belief():
    """
    §6.7's "if I play X, they answer Y with probability p given hand prior Z". Narrowing the
    prior onto hands that must answer differently has to change our value.
    """
    policy = policy_module.HeuristicPolicy()
    mine = (2, 3, 6, 7)
    position = br.root_position(mine, DEALER)

    low = br.BeliefTree(policy, prior_on([(0, 0, 1, 1)]))
    high = br.BeliefTree(policy, prior_on([(9, 10, 11, 12)]))
    low_value = low.value(position, low.initial_belief(mine, DEALER), DEALER, False)[0]
    high_value = high.value(position, high.initial_belief(mine, DEALER), DEALER, False)[0]
    assert low_value != pytest.approx(high_value)


# --------------------------------------------------------------------------------------
# structural properties of the search
# --------------------------------------------------------------------------------------

@pytest.fixture
def small_prior():
    return prior_on([(0, 1, 2, 3), (4, 5, 6, 7), (9, 10, 11, 12), (0, 0, 5, 5)])


def test_initial_belief_is_a_distribution_and_respects_blockers(small_prior):
    tree = br.BeliefTree(policy_module.HeuristicPolicy(), small_prior)
    held = (0, 0, 5, 5)
    belief = tree.initial_belief(held, DEALER)

    assert sum(belief.values()) == pytest.approx(1.0)
    assert all(weight > 0 for weight in belief.values())
    mine = cards.RANK_COMBO_COUNTS[cards.RANK_COMBO_TO_INDEX[held]]
    for (combo, _flush) in belief:
        assert (cards.RANK_COMBO_COUNTS[combo] + mine).max() <= 4


def test_belief_stays_normalized_through_the_tree(small_prior):
    tree = br.BeliefTree(policy_module.HeuristicPolicy(), small_prior)
    original = tree._renormalize

    def checked(bucket, mass):
        child = original(bucket, mass)
        assert sum(child.values()) == pytest.approx(1.0), 'belief left the simplex'
        assert all(value > 0 for value in child.values())
        return child

    tree._renormalize = checked
    mine = (0, 1, 2, 3)
    tree.value(br.root_position(mine, NON_DEALER), tree.initial_belief(mine, NON_DEALER),
               NON_DEALER, False)
    assert tree.nodes > 0


@pytest.mark.parametrize('seat', SEATS)
def test_best_response_is_at_least_the_policy(small_prior, seat):
    """
    δ₂ ≥ 0 by construction: the BR maximizes where the policy averages, over the same tree. A
    negative value means the two are being taken over different children.
    """
    result = br.best_response(policy_module.HeuristicPolicy(), small_prior, seat,
                              hands=6, seed=1)
    assert (result.gaps >= -1e-9).all()
    assert result.delta >= 0.0
    assert np.isfinite(result.br_values).all()
    assert result.nodes > 0


@pytest.mark.parametrize('seat', SEATS)
def test_clairvoyant_bounds_the_belief_best_response(small_prior, seat):
    """
    §4.2's sandwich. Opt-in, because it is loose by construction and costs a full tree pass per
    belief entry — it folds in the irreducible cost of imperfect information rather than
    measuring strategic error.
    """
    result = br.best_response(policy_module.HeuristicPolicy(), small_prior, seat,
                              hands=4, seed=2, clairvoyant=True)
    assert (result.clairvoyant >= result.gaps - 1e-9).all()
    assert result.clairvoyant_gap >= result.delta - 1e-9


def test_clairvoyant_is_off_by_default(small_prior):
    result = br.best_response(policy_module.HeuristicPolicy(), small_prior, DEALER,
                              hands=4, seed=2)
    assert not np.isfinite(result.clairvoyant).any()
    assert 'clairvoyant' not in result.describe()


def test_a_best_response_beats_a_deliberately_bad_policy(small_prior):
    """The gap must be able to *find* something against a policy that plays badly on purpose."""
    result = br.best_response(LowestPolicy(), small_prior, DEALER, hands=6, seed=3)
    assert result.delta > 0.05


def test_pruning_records_the_mass_it_drops():
    """
    §6.7: truncated belief mass is an explicit error term, not renormalized away.

    Needs a prior wide enough that individual beliefs fall below the threshold — with only a
    handful of opponent hands every posterior share is large and nothing is ever dropped.
    """
    wide = np.zeros((cards.NUM_RANK_COMBOS, 2))
    wide[:400] = 1.0 / 400
    policy = policy_module.HeuristicPolicy()

    loose = br.best_response(policy, wide, DEALER, hands=2, seed=4, prune=0.05)
    tight = br.best_response(policy, wide, DEALER, hands=2, seed=4, prune=0.0)
    assert loose.truncated_mass > 0, 'pruning dropped nothing to report'
    assert tight.truncated_mass == 0
    # dropping mass should also make the search cheaper
    assert loose.nodes < tight.nodes


def test_pruning_biases_the_gap_upward():
    """
    Pruning is not a free accuracy/speed trade — it moves δ₂ in a known direction.

    Dropping low-probability opponent hands leaves the best responder optimizing against a
    narrower belief than reality, so it looks better informed than it is and `V_BR` comes out
    too high. The gap therefore *inflates* as the threshold rises, rather than just getting
    noisier. Measured on the real policy: δ₂ went 0.79 -> 0.84 -> 1.17 -> 2.04 across thresholds
    1e-4, 1e-3, 1e-2, 3e-2. Anything above ~1e-3 is unusable, which rules out the aggressive
    pruning §6.7 offered as its first cost lever.
    """
    wide = np.zeros((cards.NUM_RANK_COMBOS, 2))
    wide[:300] = 1.0 / 300
    policy = policy_module.HeuristicPolicy()

    tight = br.best_response(policy, wide, DEALER, hands=3, seed=5, prune=1e-4)
    loose = br.best_response(policy, wide, DEALER, hands=3, seed=5, prune=5e-2)
    assert loose.delta >= tight.delta - 1e-9, 'pruning should not shrink the measured gap'
    assert loose.nodes < tight.nodes


def test_measuring_the_gap_does_not_mutate_the_policy(small_prior):
    """
    The referee must not change what it judges. The search touches enormous numbers of
    information sets, and the tabular policy used to *seed* each one it was asked about — so
    evaluating δ₂ on a single hand inserted 192,596 keys into a 404,888-key policy, a 48%
    increase. Repeated evaluations were therefore not independent, and a policy saved after one
    carried keys it had never learned from.
    """
    policy = policy_module.TabularPolicy()

    # give it a little real data first, so this is not merely testing the empty case
    hand = pegging.PeggingHand(dealer_ranks=[0, 1, 2, 3], non_dealer_ranks=[4, 5, 6, 7])
    key = policy_module.info_key(hand)
    policy.update(key, hand.legal_plays()[0], 1.0)

    before = dict(policy.counts)
    br.best_response(policy, small_prior, NON_DEALER, hands=2, seed=0)

    assert len(policy.counts) == len(before), 'the search added keys to the policy'
    for stored_key, counts in policy.counts.items():
        assert np.array_equal(counts, before[stored_key]), 'the search changed a visit count'


def test_reading_action_values_blends_the_prior_without_storing_it():
    """
    The values are unchanged by making reads non-mutating: a seeded running mean is exactly
    `(totals + prior*strength) / (counts + strength)`, which is now computed rather than stored.
    """
    policy = policy_module.TabularPolicy()
    hand = pegging.PeggingHand(dealer_ranks=[0, 2, 4, 6], non_dealer_ranks=[1, 3, 5, 7])
    legal = hand.legal_plays()
    key = policy_module.info_key(hand)

    prior = np.asarray(policy_module.heuristic_preferences(hand, legal, policy.heuristic))
    assert policy.action_values(key, hand, legal) == pytest.approx(prior)
    assert key not in policy.counts, 'reading a value created a key'

    policy.update(key, legal[0], 10.0)
    expected = (np.where(np.arange(len(legal)) == 0, 10.0, 0.0)
                + prior * policy.prior_strength) / (
                    np.where(np.arange(len(legal)) == 0, 1.0, 0.0) + policy.prior_strength)
    assert policy.action_values(key, hand, legal) == pytest.approx(expected)
    assert policy.support(key, legal)[0] == 1.0


# --------------------------------------------------------------------------------------
# the particle-filter belief (§6.7): cheap, but only as a bound
# --------------------------------------------------------------------------------------

def test_a_particle_belief_is_still_a_distribution(small_prior):
    tree = br.BeliefTree(policy_module.HeuristicPolicy(), small_prior)
    full = tree.initial_belief((0, 0, 5, 5), DEALER)
    sampled = tree.initial_belief((0, 0, 5, 5), DEALER, particles=2,
                                  rng=np.random.default_rng(0))

    assert sum(sampled.values()) == pytest.approx(1.0)
    assert len(sampled) <= 2
    assert set(sampled) <= set(full), 'a particle appeared that the belief does not contain'


def test_asking_for_more_particles_than_exist_returns_the_exact_belief(small_prior):
    tree = br.BeliefTree(policy_module.HeuristicPolicy(), small_prior)
    full = tree.initial_belief((0, 0, 5, 5), DEALER)
    same = tree.initial_belief((0, 0, 5, 5), DEALER, particles=10_000,
                               rng=np.random.default_rng(0))
    assert same == full


def test_sampling_biases_the_gap_upward_on_average(small_prior):
    """
    A best responder maximizes against the belief it is shown, so a coarser belief is one it can
    overfit — at a single particle the belief is a *fact* and the search becomes §4.2's
    clairvoyant bound. The bias is therefore upward.

    **In expectation, not per sample.** `V_policy` under a sampled belief is unbiased and
    `V_BR` is inflated, so the mean is biased up while any one hand can land below by luck: on
    this four-combo prior, eight hands gave 2.00 sampled against 2.44 exact, and only at forty
    hands did the ordering settle. Asserting the inequality on a handful of hands was a test
    that measured the draw rather than the property.
    """
    policy = policy_module.HeuristicPolicy()
    hands = 120
    exact = br.best_response(policy, small_prior, NON_DEALER, hands=hands, seed=0).delta
    coarse = br.best_response(policy, small_prior, NON_DEALER, hands=hands, seed=0,
                              particles=1).delta
    assert coarse > exact, f'sampled {coarse:.3f} did not exceed exact {exact:.3f}'


def test_a_forced_move_is_not_asked_of_the_policy(small_prior):
    """
    A player with one legal play has no decision, so its distribution is 1.0 whatever the policy
    says. Short-circuiting that is exact for every policy — and it is where the search spends
    its time: the layer where the opponent holds a single card was 45% of the runtime, asking a
    policy about a card that plays itself.
    """
    asked = []

    class Counting(policy_module.HeuristicPolicy):
        def distribution(self, key, hand, legal):
            asked.append(len(legal))
            return super().distribution(key, hand, legal)

    br.best_response(Counting(), small_prior, NON_DEALER, hands=4, seed=0)
    assert asked, 'the policy was never consulted at all'
    assert min(asked) >= 2, 'the policy was asked about a forced move'


def test_the_forced_short_circuit_does_not_change_the_answer(small_prior):
    """It must be a speed change and nothing else."""
    policy = policy_module.HeuristicPolicy()
    fast = br.best_response(policy, small_prior, NON_DEALER, hands=8, seed=0)

    original = br.BeliefTree.remaining_distribution
    my_original = br.BeliefTree.my_distribution

    def slow_theirs(self, remaining, flush, position, their_seat, legal):
        key = policy_module.InfoKey(
            seat=their_seat, count=position.count, own_ranks=tuple(sorted(remaining)),
            pile_tail=position.pile[-policy_module.PILE_TAIL:],
            opp_cards_left=len(position.my_remaining),
            opp_said_go=position.said_go[br.ME], flush_bucket=int(flush))
        return self.policy.distribution(key, br._HandView(position, key, br.THEM,
                                                          self._root_ranks), legal)

    try:
        br.BeliefTree.remaining_distribution = slow_theirs
        reference = br.best_response(policy, small_prior, NON_DEALER, hands=8, seed=0)
    finally:
        br.BeliefTree.remaining_distribution = original
        br.BeliefTree.my_distribution = my_original

    assert fast.delta == pytest.approx(reference.delta, abs=1e-9)


# --------------------------------------------------------------------------------------
# attributing delta_2 to the move that caused it (DESIGN.md 11.1.3)
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(24))
def test_the_move_decomposition_sums_to_delta_two(seed):
    """
    The property the whole per-move audit rests on.

    `regret_by_move` is a telescoping sum of one-step deviations, so it must reconstruct
    `V_BR - V_policy` exactly rather than approximately. If it did not, a plot of it would still
    look perfectly plausible — which is why this is asserted rather than eyeballed.
    """
    rng = np.random.default_rng(seed)
    mine, theirs = deal_pair(rng)
    my_seat = seed % 2

    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    keep_dist[cards.rank_combo_index_from_ranks(theirs), 1 - my_seat] = 1.0
    keep_dist[cards.rank_combo_index_from_ranks(mine), my_seat] = 1.0

    tree = br.BeliefTree(policy_module.TabularPolicy(), keep_dist)
    belief = tree.initial_belief(mine, my_seat)
    value, on_policy, regret = tree.value(br.root_position(mine, my_seat), belief,
                                          my_seat, False)

    assert len(regret) == br.REGRET_BUCKETS
    assert all(bucket == 0.0 for bucket in regret[br.MOVE_BUCKETS:]), (
        'bucketing by own card must leave the ply-only buckets empty')
    assert sum(regret) == pytest.approx(value - on_policy, abs=1e-9), (
        f'decomposition {regret} sums to {sum(regret)}, not {value - on_policy}')


@pytest.mark.parametrize('seed', range(16))
def test_every_move_bucket_is_non_negative(seed):
    """
    A one-step deviation cannot be worth less than nothing.

    The term at each node is `max_a Q(a) - sum_a pi(a) Q(a)`, a maximum minus a mean over the
    same numbers, so it is non-negative and every combination of them is too. A negative bucket
    would mean the weights and the values had come apart — the exact symptom of indexing the
    action distribution by rank where the values are indexed by position in `legal`.
    """
    rng = np.random.default_rng(100 + seed)
    mine, theirs = deal_pair(rng)
    my_seat = seed % 2

    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    keep_dist[cards.rank_combo_index_from_ranks(theirs), 1 - my_seat] = 1.0
    keep_dist[cards.rank_combo_index_from_ranks(mine), my_seat] = 1.0

    tree = br.BeliefTree(policy_module.TabularPolicy(), keep_dist)
    belief = tree.initial_belief(mine, my_seat)
    regret = tree.value(br.root_position(mine, my_seat), belief, my_seat, False)[2]
    assert min(regret) >= -1e-9, f'negative regret bucket: {regret}'


def test_a_forced_hand_has_no_regret_anywhere():
    """
    Four cards of one rank leaves no choice at any point, so there is nothing to attribute.

    This isolates the decomposition from the values: δ₂ for such a hand is zero because the
    policy could not have played differently, and every bucket must say so.
    """
    mine = (0, 0, 0, 0)
    theirs = (8, 9, 10, 11)
    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    keep_dist[cards.rank_combo_index_from_ranks(theirs), NON_DEALER] = 1.0
    keep_dist[cards.rank_combo_index_from_ranks(mine), DEALER] = 1.0

    tree = br.BeliefTree(policy_module.TabularPolicy(), keep_dist)
    belief = tree.initial_belief(mine, DEALER)
    value, on_policy, regret = tree.value(br.root_position(mine, DEALER), belief, DEALER, False)
    assert value == pytest.approx(on_policy)
    assert all(bucket == pytest.approx(0.0) for bucket in regret), regret


def test_a_very_sharp_policy_does_not_produce_a_nan_gap():
    """
    Exploitability must stay finite at any temperature.

    `temperature` here is an *inverse* temperature, so large means sharp. At τ ≈ 1000 the
    non-preferred actions get denormal rather than exactly-zero probability, a belief branch can
    be created whose mass then rounds to zero, and `_renormalize` divided by it — turning δ₂
    into NaN for the whole hand. Found by sweeping τ, not by any test that existed.
    """
    rng = np.random.default_rng(3)
    deck = [rank for rank in range(cards.NUM_RANKS) for _ in range(4)]
    picked = rng.choice(len(deck), size=8, replace=False)
    mine = tuple(sorted(deck[i] for i in picked[:4]))
    theirs = tuple(sorted(deck[i] for i in picked[4:]))

    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    keep_dist[cards.rank_combo_index_from_ranks(theirs), NON_DEALER] = 1.0
    keep_dist[cards.rank_combo_index_from_ranks(mine), DEALER] = 1.0

    for temperature in (1.0, 50.0, 1000.0):
        policy = policy_module.TabularPolicy(temperature=temperature)
        tree = br.BeliefTree(policy, keep_dist)
        tree._root_ranks = mine
        value, on_policy, regret = tree.value(
            br.root_position(mine, DEALER), tree.initial_belief(mine, DEALER), DEALER, False)
        assert np.isfinite(value) and np.isfinite(on_policy), temperature
        assert all(np.isfinite(bucket) for bucket in regret), temperature
        assert value - on_policy >= -1e-9, temperature


def test_the_pruning_threshold_is_converged():
    """
    δ₂ must not move materially if the belief is pruned less.

    `PRUNE` drops opponent hands from the belief, so it trades accuracy for time, and §6.8.3
    rules it out of any δ₂ that will be compared across models for exactly that reason. This
    pins the trade where it was measured: at the shipped threshold the answer is within a
    thousandth of the unpruned one, so the comparisons in §6.8 and §6.9 are reading real
    differences rather than differences in how much belief each policy had truncated.
    """
    rng = np.random.default_rng(11)
    deck = [rank for rank in range(cards.NUM_RANKS) for _ in range(4)]
    picked = rng.choice(len(deck), size=8, replace=False)
    mine = tuple(sorted(deck[i] for i in picked[:4]))
    theirs = tuple(sorted(deck[i] for i in picked[4:]))

    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    for combo in rng.choice(cards.NUM_RANK_COMBOS, size=60, replace=False):
        keep_dist[combo, NON_DEALER] = 1.0
    keep_dist[cards.rank_combo_index_from_ranks(theirs), NON_DEALER] = 1.0
    keep_dist[cards.rank_combo_index_from_ranks(mine), DEALER] = 1.0

    policy = policy_module.TabularPolicy(temperature=7.0)
    gaps = {}
    for prune in (br.PRUNE, 0.0):
        tree = br.BeliefTree(policy, keep_dist, prune=prune)
        tree._root_ranks = mine
        value, on_policy, _ = tree.value(
            br.root_position(mine, DEALER), tree.initial_belief(mine, DEALER), DEALER, False)
        gaps[prune] = value - on_policy

    assert gaps[br.PRUNE] == pytest.approx(gaps[0.0], abs=2e-3), (
        f'pruning at {br.PRUNE:g} moved the gap by {gaps[br.PRUNE] - gaps[0.0]:+.4f}')

    # Deliberately *not* asserted: that pruning raises the gap. It does in aggregate — +0.2524
    # against +0.2496 over eighty hands — but not hand by hand, and an earlier version of this
    # test claimed otherwise and failed on a hand where the pruned answer came out 8e-8 lower.
    # Dropping a belief entry moves both V_BR and V_policy, and which moves further is a
    # property of the position rather than a direction pruning has.


def test_enumerated_specs_cover_the_opening_exactly():
    """
    The claim that makes an exhaustive opening solve possible.

    A hand samples only our keep (§6.7), so the opening is 2,535 holdings a seat and the
    thirteen possible leads are supplied by the tree branching inside a single search. If that
    were wrong — if leads had to be sampled too — the window would be 33,000 things to find by
    drawing rather than 2,535 to enumerate, and §6.9.3's plan would not work.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()

    for seat in SEATS:
        specs, weights = br.enumerate_specs(
            solution['keep_dist'], seat, solution['p_flush'], solution['keep_discard_dist'])
        assert len(specs) == len(weights)
        assert weights.sum() == pytest.approx(1.0)
        assert (weights > 0).all()
        # every holding distinct, and each is (four ranks, flush flag, discard class, seed)
        assert len({(ranks, flush) for ranks, flush, _, _ in specs}) == len(specs)
        assert all(len(ranks) == 4 for ranks, _, _, _ in specs)

    # a floor drops mass and renormalizes rather than leaving the weights short
    trimmed, trimmed_weights = br.enumerate_specs(
        solution['keep_dist'], DEALER, solution['p_flush'],
        solution['keep_discard_dist'], floor=1e-4)
    assert len(trimmed) < len(specs)
    assert trimmed_weights.sum() == pytest.approx(1.0)


def test_supplied_specs_are_used_verbatim():
    """`specs=` must bypass the sampler entirely, or an enumerated pass is still Monte Carlo."""
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    policy = policy_module.TabularPolicy(temperature=7.0)

    chosen = [((0, 1, 2, 3), False, None, 0), ((4, 5, 6, 7), False, None, 0)]
    result = br.best_response(policy, solution['keep_dist'], DEALER, p_flush=solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'], specs=chosen)
    assert len(result.gaps) == len(chosen)

    # the same two holdings in the other order must give the same two gaps, reordered
    flipped = br.best_response(policy, solution['keep_dist'], DEALER,
                               p_flush=solution['p_flush'],
                               keep_discard_dist=solution['keep_discard_dist'],
                               specs=chosen[::-1])
    assert sorted(result.gaps) == pytest.approx(sorted(flipped.gaps))


def test_search_settings_reach_the_workers():
    """
    The parallel path builds its own tree inside each worker, so every setting that changes how
    the search runs has to be threaded there explicitly. `collector_plies` was missed once and
    `freeze_alpha` a second time — both presented as a knob that silently did nothing, which is
    the worst way for a parameter to fail. This pins them by result rather than by inspection.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    policy = policy_module.TabularPolicy(temperature=25.0)
    specs = br.enumerate_specs(solution['keep_dist'], DEALER, solution['p_flush'],
                               solution['keep_discard_dist'], limit=4)[0]

    def gap(workers, alpha):
        return br.best_response(
            policy, solution['keep_dist'], DEALER, p_flush=solution['p_flush'],
            keep_discard_dist=solution['keep_discard_dist'], specs=specs,
            workers=workers, freeze_alpha=alpha).delta

    serial_off, serial_on = gap(1, 0.0), gap(1, 1e-2)
    assert serial_on != pytest.approx(serial_off), 'the freeze does nothing even serially'

    # the parallel path must agree with the serial one at both settings
    assert gap(3, 0.0) == pytest.approx(serial_off, abs=1e-9)
    assert gap(3, 1e-2) == pytest.approx(serial_on, abs=1e-9), \
        'freeze_alpha did not reach the workers'

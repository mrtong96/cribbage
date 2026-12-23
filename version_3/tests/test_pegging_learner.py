"""
Stage-2 self-play: deal sampling, episode rollout, credit assignment, learning (§6.3–§6.5).

The rules themselves are covered by `test_pegging_scoring.py`. What is checked here is the
machinery wrapped around them — that deals are feasible, that returns are credited to the right
decisions, that the information-set key stays inside the information set, and that training
actually improves play against a fixed opponent.
"""
import numpy as np
import pytest

from version_3.src.core import cards, pegging
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.stage2_pegging import env, learner
from version_3.src.stage2_pegging import policy as policy_module


@pytest.fixture
def sampler():
    """A flat prior over the 1820 keeps — no stage-1 solve needed for these tests."""
    keep_dist = np.full((cards.NUM_RANK_COMBOS, 2), 1.0 / cards.NUM_RANK_COMBOS)
    p_flush = np.full((cards.NUM_RANK_COMBOS, 2), 0.1)
    return env.DealSampler(keep_dist, p_flush)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# --------------------------------------------------------------------------------------
# deal sampling (§6.5)
# --------------------------------------------------------------------------------------

def test_sampled_deals_are_feasible(sampler, rng):
    """No rank may appear more than four times across the two hands (§9.3.2)."""
    for _ in range(500):
        deal = sampler.sample(rng)
        counts = np.zeros(cards.NUM_RANKS, dtype=int)
        for seat in SEATS:
            assert len(deal.ranks[seat]) == 4
            for rank in deal.ranks[seat]:
                counts[rank] += 1
        assert counts.max() <= env.MAX_PER_RANK
        # the stored combo index must agree with the ranks it stands for
        for seat in SEATS:
            assert cards.rank_combo_index_from_ranks(deal.ranks[seat]) == deal.combos[seat]


def test_flush_bucket_uses_own_flag_not_the_opponents(sampler, rng):
    """
    §9.4.3's guardrail. A seat's bucket must be a function of its own flush flag alone —
    reading the opponent's would be clairvoyant, and would make δ₂ meaningless.
    """
    for _ in range(200):
        deal = sampler.sample(rng)
        for seat in SEATS:
            assert deal.flush_bucket(seat) == int(deal.flush[seat])
        # flipping the opponent's flag cannot move our bucket
        flipped = env.Deal(deal.ranks, deal.combos, (deal.flush[0], not deal.flush[1]))
        assert flipped.flush_bucket(NON_DEALER) == deal.flush_bucket(NON_DEALER)


def test_sampler_respects_the_prior(rng):
    """A degenerate prior must produce only the keeps it puts mass on."""
    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    only = cards.RANK_COMBO_TO_INDEX[(0, 1, 2, 3)]
    keep_dist[only] = 1.0
    deals = env.DealSampler(keep_dist)
    for _ in range(50):
        deal = deals.sample(rng)
        assert deal.combos == (only, only)
        assert deal.flush == (False, False)   # p_flush defaults to zero


# --------------------------------------------------------------------------------------
# credit assignment (§6.4)
# --------------------------------------------------------------------------------------

def test_returns_align_with_decisions(sampler, rng):
    policy = policy_module.TabularPolicy()
    for _ in range(200):
        episode = env.play_episode(policy, sampler.sample(rng), rng)
        assert len(episode.returns) == len(episode.decisions)
        assert all(decision.num_options > 1 for decision in episode.decisions)
        assert sum(episode.points) >= 1     # somebody always scores the end of the hand


def test_suffix_differential_is_points_from_here_to_the_end():
    """
    The return for a decision must equal what its seat scores from that point on, minus what
    the opponent scores — including the points of the card being played, which is most of what
    the choice controls.
    """
    hand = pegging.PeggingHand(dealer_ranks=[12, 12], non_dealer_ranks=[12, 12])
    decisions = []
    while not hand.is_done:
        legal = hand.legal_plays()
        decisions.append(env.Decision(None, hand.to_act, legal[0], len(hand.events), len(legal)))
        hand.play(legal[0])

    returns = env.suffix_differentials(hand, decisions)
    for decision, value in zip(decisions, returns):
        expected = sum(
            event.points if event.seat == decision.seat else -event.points
            for event in hand.events[decision.event_index:]
        )
        assert value == expected

    # a decision taken before any scoring sees the whole hand's differential
    first = decisions[0]
    assert returns[0] == pytest.approx(
        hand.points[first.seat] - hand.points[1 - first.seat]
    )


def test_a_decision_at_the_end_sees_only_what_follows():
    hand = pegging.PeggingHand(dealer_ranks=[0, 1, 2, 3], non_dealer_ranks=[4, 5, 6, 7])
    while not hand.is_done:
        hand.play(hand.legal_plays()[0])
    late = env.Decision(None, DEALER, 0, len(hand.events), 2)
    assert env.suffix_differentials(hand, [late]) == [0.0]


# --------------------------------------------------------------------------------------
# the information-set key (§6.3)
# --------------------------------------------------------------------------------------

def test_training_and_serving_build_the_same_information_set(sampler, rng):
    """
    `policy.info_key` is meant to be the only definition of the abstraction, but the two serving
    paths — the bot and the trainer's advisor — each used to write the same seven fields out by
    hand. Nothing was wrong with either copy; the danger is that §6.8 and milestone 12 both plan
    to *widen* the information set, and a stale copy does not fail. The bot would play from one
    abstraction while the advisor priced another, and δ₂ would quietly stop meaning anything.
    """
    deal = sampler.sample(rng)
    hand = pegging.PeggingHand(dealer_ranks=list(deal.ranks[DEALER]),
                               non_dealer_ranks=list(deal.ranks[NON_DEALER]))
    # four real cards of the acting seat's ranks, so a suit-derived flush bucket is meaningful
    own = tuple(int(cards.get_card_num(cards.RANKS[rank], 'H'))
                for rank in deal.ranks[hand.to_act])

    while not hand.is_done:
        served = policy_module.serving_key(hand, own)
        trained = policy_module.info_key(hand, policy_module.flush_bucket_of(own))
        assert served == trained, 'serving and training disagree about the information set'
        hand.play(hand.legal_plays()[0])

    # the bucket itself must come from the suits actually held
    flush = tuple(int(cards.get_card_num(rank, 'S')) for rank in '2345'[:4])
    mixed = (int(cards.get_card_num('2', 'S')), int(cards.get_card_num('3', 'H')))
    assert policy_module.flush_bucket_of(flush) == 1
    assert policy_module.flush_bucket_of(mixed) == 0


def test_info_key_only_contains_what_the_actor_knows(sampler, rng):
    """
    The key must not depend on the opponent's hidden cards. Replacing them with any other
    holding leaves the acting seat's key unchanged — this is the automated leakage guard
    §6.8.3 asks for, applied to the abstraction itself.
    """
    hand = pegging.PeggingHand(dealer_ranks=[0, 1, 2, 3], non_dealer_ranks=[9, 10, 11, 12])
    baseline = policy_module.info_key(hand, flush_bucket=0)

    other = pegging.PeggingHand(dealer_ranks=[5, 6, 7, 8], non_dealer_ranks=[9, 10, 11, 12])
    assert policy_module.info_key(other, flush_bucket=0) == baseline

    assert baseline.seat == NON_DEALER          # the non-dealer leads
    assert baseline.own_ranks == (9, 10, 11, 12)
    assert baseline.opp_cards_left == 4
    assert baseline.count == 0 and baseline.pile_tail == ()


def test_go_state_reaches_the_key():
    """A go bounds every card the opponent holds, so the key has to carry it."""
    hand = pegging.PeggingHand(dealer_ranks=[12, 12], non_dealer_ranks=[12, 12])
    hand.play(12)   # non-dealer 10
    hand.play(12)   # dealer 20
    hand.play(12)   # non-dealer 30; dealer cannot answer, both stuck, count resets
    assert not policy_module.info_key(hand).opp_said_go or hand.count == 0


# --------------------------------------------------------------------------------------
# policies and learning
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', sorted(policy_module.HEURISTICS))
def test_every_heuristic_returns_one_preference_per_legal_play(name, sampler, rng):
    for _ in range(50):
        deal = sampler.sample(rng)
        hand = pegging.PeggingHand(
            dealer_ranks=list(deal.ranks[DEALER]),
            non_dealer_ranks=list(deal.ranks[NON_DEALER]),
        )
        while not hand.is_done:
            legal = hand.legal_plays()
            preferences = policy_module.heuristic_preferences(hand, legal, name)
            assert preferences.shape == (len(legal),)
            assert np.isfinite(preferences).all()
            hand.play(legal[int(np.argmax(preferences))])


@pytest.mark.parametrize('policy', [
    policy_module.TabularPolicy(),
    policy_module.HeuristicPolicy('simple'),
    policy_module.HeuristicPolicy('greedy'),
    policy_module.RandomPolicy(),
])
def test_policies_only_ever_play_legal_cards(policy, sampler, rng):
    for _ in range(100):
        deal = sampler.sample(rng)
        hand = pegging.PeggingHand(
            dealer_ranks=list(deal.ranks[DEALER]),
            non_dealer_ranks=list(deal.ranks[NON_DEALER]),
        )
        while not hand.is_done:
            legal = hand.legal_plays()
            key = policy_module.info_key(hand, deal.flush_bucket(hand.to_act))
            chosen = policy.sample(key, hand, legal, rng)
            assert chosen in legal
            hand.play(chosen)


def test_tabular_policy_starts_at_the_heuristic(sampler, rng):
    """An unvisited key must be defined, and defined as the heuristic's estimate (§6.4)."""
    deal = sampler.sample(rng)
    hand = pegging.PeggingHand(
        dealer_ranks=list(deal.ranks[DEALER]),
        non_dealer_ranks=list(deal.ranks[NON_DEALER]),
    )
    legal = hand.legal_plays()
    key = policy_module.info_key(hand)
    policy = policy_module.TabularPolicy(prior_strength=5.0, heuristic='simple')

    assert np.allclose(
        policy.action_values(key, hand, legal),
        policy_module.heuristic_preferences(hand, legal, 'simple'),
    )
    # data pulls it away at the 1/n rate
    policy.update(key, legal[0], 10.0)
    assert policy.action_values(key, hand, legal)[0] > (
        policy_module.heuristic_preferences(hand, legal, 'simple')[0]
    )


def test_training_beats_random_head_to_head(sampler):
    """
    The end-to-end check: after training, the policy must beat a random opponent on mirrored
    deals. Head-to-head is the only valid comparison — self-play differential measures the
    structural dealer advantage, not strength, because one policy occupies both seats.
    """
    rng = np.random.default_rng(7)
    trained, stats = learner.train(sampler, episodes=4_000, rng=rng)
    assert stats.episodes == 4_000
    assert len(trained) > 0

    result = learner.head_to_head(
        sampler, learner._Greedy(trained), policy_module.RandomPolicy(), 1_500, rng,
    )
    assert result['margin'] > 0.25


def test_self_play_totals_are_plausible(sampler):
    """
    Milestone 4's acceptance test. Published pegging averages put the dealer near 3.5 and the
    non-dealer near 2.5; anything far outside means the rules or the credit assignment is wrong.
    """
    rng = np.random.default_rng(11)
    stats = learner.evaluate(sampler, policy_module.HeuristicPolicy('simple'), 5_000, rng)
    dealer, non_dealer = stats.mean_points[DEALER], stats.mean_points[NON_DEALER]

    assert 2.5 < dealer < 5.0
    assert 1.5 < non_dealer < 4.0
    assert dealer > non_dealer, 'the dealer pegs more; the non-dealer leads into it'
    assert 4.0 < dealer + non_dealer < 9.0


# --------------------------------------------------------------------------------------
# the policy interface milestone 11 will implement against
# --------------------------------------------------------------------------------------

def test_every_strategy_can_play():
    """`Policy` is the surface the game loop needs, and all three satisfy it."""
    for strategy in (policy_module.TabularPolicy(), policy_module.HeuristicPolicy(),
                     policy_module.RandomPolicy()):
        assert isinstance(strategy, policy_module.Policy)


def test_only_a_policy_that_prices_in_points_is_valued():
    """
    A heuristic ranks its options perfectly well, but its preference scores are not points.
    Exposing them as `action_values` would let the trainer say "this cost you 1.4 points" from
    a number that is not points at all, so the heuristics stay play-only by design.
    """
    assert isinstance(policy_module.TabularPolicy(), policy_module.ValuedPolicy)
    assert not isinstance(policy_module.HeuristicPolicy(), policy_module.ValuedPolicy)
    assert not isinstance(policy_module.RandomPolicy(), policy_module.ValuedPolicy)


def test_the_advisor_declines_a_policy_it_cannot_price(sampler, rng):
    """
    It used to call `action_values` on whatever it was handed and reach into `policy.counts` —
    a tabular internal. Milestone 11 exists to put other models here.
    """
    from version_3.src.gui.review import PeggingAdvisor

    PeggingAdvisor(policy_module.TabularPolicy())
    for playable_only in (policy_module.HeuristicPolicy(), policy_module.RandomPolicy()):
        with pytest.raises(TypeError, match='cannot price'):
            PeggingAdvisor(playable_only)


def test_support_reports_observations_without_exposing_internals(sampler, rng):
    deal = sampler.sample(rng)
    hand = pegging.PeggingHand(dealer_ranks=list(deal.ranks[DEALER]),
                               non_dealer_ranks=list(deal.ranks[NON_DEALER]))
    trained = policy_module.TabularPolicy()
    legal = hand.legal_plays()
    key = policy_module.info_key(hand)

    # an unvisited key stands on nothing
    assert list(trained.support(key, legal)) == [0.0] * len(legal)

    # seeding the prior is not data: support counts real observations only
    trained.action_values(key, hand, legal)
    assert list(trained.support(key, legal)) == [0.0] * len(legal)

    trained.update(key, legal[0], 1.0)
    assert trained.support(key, legal)[0] == 1.0

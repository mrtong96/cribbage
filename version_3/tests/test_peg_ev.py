"""
`peg_ev` extraction and shrinkage (DESIGN.md §6.6, §4.5, §8.4).

`peg_ev` is the whole interface between the two stages, so the properties that matter are the
ones that would silently corrupt stage 1: the sign convention, the shrinkage, and whether
common random numbers actually hold the deals fixed across policies.
"""
import numpy as np
import pytest

from version_3.src.core import cards, pairs
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.stage2_pegging import env, evaluate
from version_3.src.stage2_pegging import policy as policy_module


@pytest.fixture(scope='module')
def sampler_with_joint():
    """The real solved stage-1 output, which is what carries the §9.4.2 joint."""
    from version_3.src.stage1_discard import solver as stage1
    if not stage1.SOLUTION_CACHE.exists():
        pytest.skip('stage-1 solution not built')
    solution = stage1.load_solution()
    if 'keep_discard_dist' not in solution:
        pytest.skip('solution predates the §9.4.2 joint; re-run the solver')
    return env.DealSampler(solution['keep_dist'], solution['p_flush'],
                           keep_discard_dist=solution['keep_discard_dist']), solution


@pytest.fixture
def sampler():
    keep_dist = np.full((cards.NUM_RANK_COMBOS, 2), 1.0 / cards.NUM_RANK_COMBOS)
    return env.DealSampler(keep_dist)


@pytest.fixture
def table(sampler):
    return evaluate.estimate_peg_ev(
        sampler, policy_module.HeuristicPolicy('simple'), episodes=4_000, regularization=0.0,
    )


def test_shape_and_finiteness(table):
    assert table.values.shape == (cards.NUM_RANK_COMBOS, 2)
    assert np.isfinite(table.values).all(), 'stage 1 indexes every cell; none may be nan'


def test_population_means_are_equal_and_opposite(table):
    """
    §8.4. `peg_ev` is a differential, so reweighted to the true prior the two seats must sum to
    zero. A break here would have stage 1 rewarding exactly the keeps it should be avoiding.

    The check is on `population_mean`, not the pooled `seat_mean`: each seat's samples are
    averaged over a regularized hand distribution, and the two regularized populations differ,
    so the pooled means have no reason to be opposite. The tolerance is statistical rather than
    a constant — see `check_invariants`.
    """
    evaluate.check_invariants(table)
    total = table.population_mean[DEALER] + table.population_mean[NON_DEALER]
    assert abs(total) < 5 * float(np.sqrt((table.population_stderr ** 2).sum()))


def test_a_sign_error_is_caught_at_any_episode_count(table):
    flipped = evaluate.PegEvTable(
        table.values, table.raw_mean, table.counts, table.stderr, table.seat_mean,
        np.array([table.population_mean[NON_DEALER], -table.population_mean[DEALER]]),
        table.population_stderr, table.episodes, table.shrinkage,
    )
    with pytest.raises(ValueError, match='not opposite'):
        evaluate.check_invariants(flipped)


def test_every_episode_contributes_exactly_one_cell_sample(table):
    """
    Only the *agent's* cell is recorded. The opponent's cell would have been sampled against an
    agent drawn from the regularized distribution rather than the true prior, so pooling it in
    would contaminate exactly the common cells that matter most.
    """
    assert table.counts.sum() == table.episodes
    # the seats alternate as agent, so each holds about half
    assert table.counts.sum(axis=0) == pytest.approx(table.episodes / 2, rel=0.02)


def test_shrinkage_pulls_unseen_cells_to_the_seat_mean(sampler):
    """A cell with no data must fall back to the seat mean, not to zero or to nan."""
    table = evaluate.estimate_peg_ev(
        sampler, policy_module.RandomPolicy(), episodes=300, regularization=0.0,
    )
    unseen = table.counts[:, DEALER] == 0
    assert unseen.any(), 'expected some cells to go unsampled at this episode count'
    # the fallback is the *population* mean — keep_dist-weighted — not the pooled mean, which
    # stratification deliberately skews toward rare keeps
    assert table.values[unseen, DEALER] == pytest.approx(table.population_mean[DEALER], abs=1e-4)
    assert np.isnan(table.raw_mean[unseen, DEALER]).all()


def test_zero_shrinkage_reproduces_the_raw_mean(sampler):
    table = evaluate.estimate_peg_ev(
        sampler, policy_module.HeuristicPolicy(), episodes=2_000, shrinkage=0.0, regularization=0.0,
    )
    seen = table.counts > 0
    assert table.values[seen] == pytest.approx(table.raw_mean[seen], abs=1e-4)


def test_more_shrinkage_moves_cells_toward_the_mean(sampler):
    weak = evaluate.estimate_peg_ev(sampler, policy_module.HeuristicPolicy(), 2_000, shrinkage=1.0, regularization=0.0)
    strong = evaluate.estimate_peg_ev(sampler, policy_module.HeuristicPolicy(), 2_000, shrinkage=500.0, regularization=0.0)
    spread_weak = weak.values.max(axis=0) - weak.values.min(axis=0)
    spread_strong = strong.values.max(axis=0) - strong.values.min(axis=0)
    assert (spread_strong < spread_weak).all()


def test_common_random_numbers_hold_the_deals_fixed(sampler):
    """
    §4.5. The deal stream must depend only on `deal_seed`, not on the policy — otherwise the
    drift between outer iterations measures resampling noise rather than policy change.
    """
    first = evaluate.estimate_peg_ev(
        sampler, policy_module.HeuristicPolicy('simple'), 1_500, deal_seed=7, regularization=0.0)
    second = evaluate.estimate_peg_ev(
        sampler, policy_module.RandomPolicy(), 1_500, deal_seed=7, regularization=0.0)
    # two very different policies, identical cards dealt
    assert np.array_equal(first.counts, second.counts)


def test_regularization_covers_keeps_the_policy_avoids():
    """
    §6.6. Under `keep_dist` alone the keeps the policy avoids get no data, so they fall back to
    the population mean — the wrong answer for a keep that is bad, since arguing against bad
    keeps is the pegging term's whole job.
    """
    narrow = np.zeros((cards.NUM_RANK_COMBOS, 2))
    narrow[:200] = 1.0 / 200
    concentrated = env.DealSampler(narrow)
    policy = policy_module.HeuristicPolicy()

    without = evaluate.estimate_peg_ev(concentrated, policy, 20_000, regularization=0.0)
    with_ = evaluate.estimate_peg_ev(concentrated, policy, 20_000, regularization=0.5)
    assert (with_.counts == 0).sum() < (without.counts == 0).sum() / 5


def test_only_the_agent_hand_is_regularized():
    """
    The opponent must stay on the true prior. Widening both hands would measure each cell
    against an opponent nobody would hold, biasing the cell rather than just re-weighting how
    often it is visited.
    """
    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    allowed = [cards.RANK_COMBO_TO_INDEX[c] for c in [(0, 1, 2, 3), (4, 5, 6, 7)]]
    keep_dist[allowed] = 0.5
    sampler = env.DealSampler(keep_dist, regularization=0.9)

    rng = np.random.default_rng(0)
    seen_agent = set()
    for index in range(300):
        agent_seat = index % 2
        deal = sampler.sample_regularized(agent_seat, rng)
        seen_agent.add(deal.combos[agent_seat])
        assert deal.combos[1 - agent_seat] in allowed, 'the opponent must stay on the prior'
    assert len(seen_agent) > 10, 'the agent hand should range beyond the prior'


def test_dealer_holds_the_pegging_advantage(table):
    """Sanity: the dealer pegs more than the non-dealer, so its mean differential is positive."""
    assert table.seat_mean[DEALER] > 0.0
    assert table.seat_mean[NON_DEALER] < 0.0


def test_round_trip(table, tmp_path):
    path = tmp_path / evaluate.CACHE_NAME
    evaluate.save_peg_ev(table, path)
    loaded = evaluate.load_peg_ev(path)
    assert np.array_equal(loaded.values, table.values)
    assert np.array_equal(loaded.counts, table.counts)
    assert loaded.episodes == table.episodes
    evaluate.check_invariants(loaded)


# --------------------------------------------------------------------------------------
# blockers: what the sampler enforces, and the gap it leaves (§9.4.2)
# --------------------------------------------------------------------------------------

def test_feasibility_blocks_on_the_two_keeps_only():
    """
    Pins what the sampler actually enforces, so the limit is documented rather than accidental.

    It rejects deals where the two four-card keeps use a rank more than four times. That is a
    hard 0/1 constraint on eight cards.
    """
    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    four_aces = cards.RANK_COMBO_TO_INDEX[(0, 0, 0, 0)]
    ace_high = cards.RANK_COMBO_TO_INDEX[(0, 1, 2, 3)]
    keep_dist[four_aces] = keep_dist[ace_high] = 0.5
    sampler = env.DealSampler(keep_dist)

    rng = np.random.default_rng(0)
    for _ in range(200):
        deal = sampler.sample(rng)
        counts = sum(cards.RANK_COMBO_COUNTS[c] for c in deal.combos)
        assert counts.max() <= env.MAX_PER_RANK
        # four aces opposite an ace-holding keep is impossible, so it never appears
        assert not (deal.combos[0] == four_aces and deal.combos[1] == ace_high)


def test_discards_block_when_the_joint_is_supplied():
    """
    §9.4.2's fix, and the inversion of the test that used to pin the defect.

    A player knows **six** cards — four kept and two discarded — so twelve are accounted for
    across the table, not eight. Given the joint, a hand of four aces can no longer be dealt
    opposite an opponent who discarded an ace, because the sampler now sees all twelve ranks.
    """
    four_aces = cards.RANK_COMBO_TO_INDEX[(0, 0, 0, 0)]
    no_aces = cards.RANK_COMBO_TO_INDEX[(1, 2, 3, 4)]
    ace_discard = pairs.convert_cards_to_vector_index(
        cards.parse_card('AH'), cards.parse_card('KS'))

    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    keep_dist[four_aces, DEALER] = 1.0
    keep_dist[no_aces, NON_DEALER] = 1.0

    # the non-dealer always throws a hand containing an ace, so no deal is possible at all
    joint = np.zeros((cards.NUM_RANK_COMBOS, pairs.NUM_PAIR_CLASSES, 2))
    joint[no_aces, ace_discard, NON_DEALER] = 1.0
    joint[four_aces, pairs.convert_cards_to_vector_index(
        cards.parse_card('KH'), cards.parse_card('QS')), DEALER] = 1.0

    blind = env.DealSampler(keep_dist)
    aware = env.DealSampler(keep_dist, keep_discard_dist=joint)
    assert not blind.models_discards and aware.models_discards

    # without the joint the deal is accepted: only the kept cards are checked
    assert blind.sample(np.random.default_rng(0)).combos == (no_aces, four_aces)

    # with it, the fifth ace is seen and the deal is refused
    with pytest.raises(env.InfeasibleStratum):
        aware.sample(np.random.default_rng(0))


def test_sampled_deals_use_all_twelve_ranks(sampler_with_joint):
    """Every sampled deal must be dealable from one deck across all twelve known cards."""
    sampler, _ = sampler_with_joint
    rng = np.random.default_rng(0)
    for _ in range(300):
        deal = sampler.sample(rng)
        counts = np.zeros(cards.NUM_RANKS, dtype=int)
        for seat in SEATS:
            for rank in deal.ranks[seat]:
                counts[rank] += 1
            assert deal.discards[seat] != env.UNKNOWN_DISCARD
            counts += pairs.PAIR_CLASS_RANK_COUNTS[deal.discards[seat]]
        assert counts.sum() == 12
        assert counts.max() <= env.MAX_PER_RANK


def test_the_joint_marginalizes_to_the_keep_prior(sampler_with_joint):
    """The joint must be a refinement of `keep_dist`, not a different distribution."""
    _, solution = sampler_with_joint
    assert np.allclose(solution['keep_discard_dist'].sum(axis=1), solution['keep_dist'])


def test_discards_keep_their_suitedness(sampler_with_joint):
    """
    §9.4.3: the discard stays a 169-class rather than collapsing to a rank pair. Blocking only
    needs the ranks, but the suitedness is evidence about whether the opponent kept a flush, so
    collapsing it here would make that signal harder to recover downstream.
    """
    _, solution = sampler_with_joint
    joint = solution['keep_discard_dist']
    assert joint.shape[1] == pairs.NUM_PAIR_CLASSES == 169

    # suited and offsuit versions of one rank pair are distinct classes and both carry mass
    suited = pairs.convert_cards_to_vector_index(
        cards.parse_card('5H'), cards.parse_card('TH'))
    offsuit = pairs.convert_cards_to_vector_index(
        cards.parse_card('5H'), cards.parse_card('TS'))
    assert suited != offsuit
    assert np.array_equal(pairs.PAIR_CLASS_RANK_COUNTS[suited],
                          pairs.PAIR_CLASS_RANK_COUNTS[offsuit])
    assert joint[:, suited, :].sum() > 0 and joint[:, offsuit, :].sum() > 0


# --------------------------------------------------------------------------------------
# policy persistence
# --------------------------------------------------------------------------------------

def test_info_key_survives_the_int64_encoding():
    """
    Every field of an `InfoKey` has to come back exactly, including the empty slots. The packing
    is what lets a trained policy be stored as arrays rather than a pickled dict — and it is the
    encoding §10.5 wants for a batched stepper, so a silent truncation here would be felt twice.
    """
    from version_3.src.stage2_pegging.policy import InfoKey, decode_key, encode_key

    cases = [
        InfoKey(0, 0, (), (), 0, False, 0),
        InfoKey(1, 30, (0, 1, 2, 3), (12, 11, 10, 9), 4, True, 1),
        InfoKey(1, 15, (5,), (7, 7), 2, False, 3),
        InfoKey(0, 21, (12, 12, 12, 12), (), 1, True, 15),
    ]
    for key in cases:
        assert decode_key(encode_key(key)) == key
    assert len({encode_key(key) for key in cases}) == len(cases)


def test_policy_round_trips_through_disk(tmp_path):
    from version_3.src.stage2_pegging import learner
    from version_3.src.stage2_pegging import policy as policy_module

    keep_dist = np.full((cards.NUM_RANK_COMBOS, 2), 1.0 / cards.NUM_RANK_COMBOS)
    sampler = env.DealSampler(keep_dist)
    trained, _ = learner.train(sampler, 3_000, rng=np.random.default_rng(0))

    path = tmp_path / policy_module.CACHE_NAME
    policy_module.save_policy(trained, path)
    loaded = policy_module.load_policy(path)

    assert len(loaded) == len(trained)
    for key in trained.totals:
        assert np.allclose(loaded.totals[key], trained.totals[key], rtol=1e-6)
        assert np.allclose(loaded.counts[key], trained.counts[key], rtol=1e-6)
    assert policy_module.policy_fingerprint(loaded) == policy_module.policy_fingerprint(trained)


def test_fingerprint_changes_when_the_policy_does(tmp_path):
    """§11.5's header stores this so two runs of 'v3 vs v3' stay distinguishable."""
    from version_3.src.stage2_pegging import learner
    from version_3.src.stage2_pegging import policy as policy_module

    keep_dist = np.full((cards.NUM_RANK_COMBOS, 2), 1.0 / cards.NUM_RANK_COMBOS)
    sampler = env.DealSampler(keep_dist)
    first, _ = learner.train(sampler, 2_000, rng=np.random.default_rng(0))
    second, _ = learner.train(sampler, 2_000, rng=np.random.default_rng(1))
    assert policy_module.policy_fingerprint(first) != policy_module.policy_fingerprint(second)

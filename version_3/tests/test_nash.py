"""
The equilibrium-seeking prototype (DESIGN.md §6.9).

Two things here are load-bearing and both are checked against an independent computation rather
than asserted: the advantages the search collects as it values (`BeliefTree.collector`) must
equal what a standalone walker finds by re-valuing, and the warm start must reproduce the base
policy exactly, since every later claim is "the difference is the update, not the initialization".
"""
import numpy as np
import pytest

from version_3.src.core import cards, pegging
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.stage2_pegging import best_response as br
from version_3.src.stage2_pegging import nash
from version_3.src.stage2_pegging import policy as policy_module


def pinned_tree(mine, theirs, my_seat, policy=None):
    keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2))
    keep_dist[cards.rank_combo_index_from_ranks(theirs), 1 - my_seat] = 1.0
    keep_dist[cards.rank_combo_index_from_ranks(mine), my_seat] = 1.0
    # `policy is None`, not `policy or ...`: `TabularPolicy.__len__` is its key count, so an
    # untrained policy is **falsy** and `or` silently substituted a default one — which meant
    # every test passing a custom empty policy was quietly testing the default instead.
    tree = br.BeliefTree(
        policy_module.TabularPolicy() if policy is None else policy, keep_dist)
    tree._root_ranks = mine
    return tree


def deal(rng):
    deck = [rank for rank in range(cards.NUM_RANKS) for _ in range(4)]
    picked = rng.choice(len(deck), size=8, replace=False)
    ranks = [deck[index] for index in picked]
    return tuple(sorted(ranks[:4])), tuple(sorted(ranks[4:]))


@pytest.mark.parametrize('seed', range(16))
def test_the_riding_collector_agrees_with_the_standalone_walker(seed):
    """
    The fast path collects while the search values; the walker re-values from scratch.

    They reach the same nodes by different routes — one carries reach downward through
    `_our_node` and `_their_node`, the other rebuilds every subtree — so agreement on all four
    accumulators is a genuine two-implementation check on the reach arithmetic, which is the
    part with nowhere else to show an error.
    """
    rng = np.random.default_rng(seed)
    mine, theirs = deal(rng)
    my_seat = seed % 2

    fast_tree = pinned_tree(mine, theirs, my_seat)
    riding = nash.Accumulator()
    fast_tree.collector = riding
    fast_tree.collector_depth = 2
    belief = fast_tree.initial_belief(mine, my_seat)
    fast_tree.value(br.root_position(mine, my_seat), belief, my_seat, False)

    slow_tree = pinned_tree(mine, theirs, my_seat)
    walked = nash.Accumulator()
    nash.walk(slow_tree, br.root_position(mine, my_seat),
              slow_tree.initial_belief(mine, my_seat), my_seat, False, 1.0, walked, depth=2)

    assert set(riding.gradient) == set(walked.gradient)
    assert riding.collected == pytest.approx(walked.collected, abs=1e-9)
    for key in riding.gradient:
        for name in ('gradient', 'regret', 'strategy', 'best'):
            assert getattr(riding, name)[key] == pytest.approx(
                getattr(walked, name)[key], abs=1e-9), (name, key)


@pytest.mark.parametrize('seed', range(16))
def test_collected_regret_matches_the_move_decomposition(seed):
    """
    Restricted to our first decision, the accumulator and `value`'s move buckets are the same
    number computed by different routes — one accumulated downward, one returned upward.
    """
    rng = np.random.default_rng(seed)
    mine, theirs = deal(rng)
    my_seat = seed % 2

    plain = pinned_tree(mine, theirs, my_seat)
    regret_by_move = plain.value(br.root_position(mine, my_seat),
                                 plain.initial_belief(mine, my_seat), my_seat, False)[2]

    tree = pinned_tree(mine, theirs, my_seat)
    accumulator = nash.Accumulator()
    tree.collector = accumulator
    tree.collector_depth = 1
    tree.value(br.root_position(mine, my_seat), tree.initial_belief(mine, my_seat),
               my_seat, False)
    assert accumulator.collected == pytest.approx(regret_by_move[0], abs=1e-9)


@pytest.mark.parametrize('seed', range(10))
def test_the_advantage_is_zero_mean_under_the_policy(seed):
    """`Σ_a π(a)·advantage(a) = 0` by definition — a non-zero mean means weights and values
    have come apart, which is the classic rank-vs-position indexing bug."""
    rng = np.random.default_rng(300 + seed)
    mine, theirs = deal(rng)
    my_seat = seed % 2
    tree = pinned_tree(mine, theirs, my_seat)
    accumulator = nash.Accumulator()
    tree.collector = accumulator
    tree.collector_depth = 2
    tree.value(br.root_position(mine, my_seat), tree.initial_belief(mine, my_seat),
               my_seat, False)

    for key, regret in accumulator.regret.items():
        played = accumulator.strategy[key]
        if played.sum() <= 0:
            continue
        weights = played / played.sum()
        assert float(weights @ (regret / played.sum())) == pytest.approx(0.0, abs=1e-8), key


def test_collection_stops_at_the_depth_asked_for():
    rng = np.random.default_rng(7)
    mine, theirs = deal(rng)
    for depth in (1, 2, 3):
        tree = pinned_tree(mine, theirs, DEALER)
        accumulator = nash.Accumulator()
        tree.collector = accumulator
        tree.collector_depth = depth
        tree.value(br.root_position(mine, DEALER), tree.initial_belief(mine, DEALER),
                   DEALER, False)
        for key in accumulator.gradient:
            played = br.MOVE_BUCKETS - len(key.own_ranks)
            assert played < depth, f'depth {depth} collected a card-#{played + 1} key'


def test_attaching_a_collector_does_not_change_the_gap():
    """Measuring must not perturb: δ₂ has to be identical with and without collection."""
    rng = np.random.default_rng(21)
    mine, theirs = deal(rng)
    plain = pinned_tree(mine, theirs, DEALER)
    quiet = plain.value(br.root_position(mine, DEALER),
                        plain.initial_belief(mine, DEALER), DEALER, False)

    tree = pinned_tree(mine, theirs, DEALER)
    tree.collector = nash.Accumulator()
    tree.collector_depth = 2
    loud = tree.value(br.root_position(mine, DEALER), tree.initial_belief(mine, DEALER),
                      DEALER, False)
    assert loud[0] == pytest.approx(quiet[0])
    assert loud[1] == pytest.approx(quiet[1])
    assert loud[2] == pytest.approx(quiet[2])


# --------------------------------------------------------------------------------------
# the weight parameterization
# --------------------------------------------------------------------------------------

class Warm:
    """A base policy that is uniformly 'well visited', to isolate the weight machinery."""

    def __init__(self, played):
        self.played = np.asarray(played, dtype=np.float64)

    def __len__(self):
        return 1

    def distribution(self, key, hand, legal):
        row = self.played[list(legal)]
        return row / row.sum()

    def action_values(self, key, hand, legal):
        return self.played[list(legal)]

    def best(self, key, hand, legal):
        return int(legal[int(np.argmax(self.played[list(legal)]))])

    def support(self, key, legal):
        return np.full(len(legal), 1000.0)


@pytest.mark.parametrize('temperature', [0.5, 1.0, 2.5])
def test_the_warm_start_reproduces_the_base_exactly(temperature):
    """
    Iteration zero must *be* the champion.

    A softmax is invertible up to a constant, so `w = log(p)/τ` replays `p`. If this drifted,
    every later comparison would be measuring the reinitialization rather than the update.
    """
    played = np.zeros(cards.NUM_RANKS)
    played[[0, 4, 7, 11]] = [0.5, 0.2, 0.25, 0.05]
    base = Warm(played)
    policy = nash.WeightPolicy(base, temperature=temperature)

    hand = pegging.PeggingHand(dealer_ranks=[1, 2, 3, 5], non_dealer_ranks=[0, 4, 7, 11])
    legal = hand.legal_plays()
    key = policy_module.info_key(hand, 0)
    expected = base.distribution(key, hand, legal)

    policy.warm_start(key, legal, expected)
    assert policy.distribution(key, hand, legal) == pytest.approx(expected)


def test_a_zero_rate_step_leaves_the_policy_untouched():
    """A step of size zero must be exactly a no-op, warm start included."""
    played = np.zeros(cards.NUM_RANKS)
    played[[0, 4, 7, 11]] = [0.4, 0.3, 0.2, 0.1]
    base = Warm(played)
    policy = nash.WeightPolicy(base, temperature=1.0)

    hand = pegging.PeggingHand(dealer_ranks=[1, 2, 3, 5], non_dealer_ranks=[0, 4, 7, 11])
    legal = hand.legal_plays()
    key = policy_module.info_key(hand, 0)
    before = base.distribution(key, hand, legal)

    accumulator = nash.Accumulator()
    accumulator.observe(key, legal, np.array([1.0, -2.0, 0.5, 3.0]),
                        np.asarray(before), 1.0, 0.0)
    policy.step(accumulator, rate=0.0)
    assert policy.covered == 1
    assert policy.distribution(key, hand, legal) == pytest.approx(before)


def test_a_step_moves_probability_toward_the_better_action():
    played = np.zeros(cards.NUM_RANKS)
    played[[0, 4, 7, 11]] = [0.25, 0.25, 0.25, 0.25]
    base = Warm(played)
    policy = nash.WeightPolicy(base, temperature=1.0)

    hand = pegging.PeggingHand(dealer_ranks=[1, 2, 3, 5], non_dealer_ranks=[0, 4, 7, 11])
    legal = hand.legal_plays()
    key = policy_module.info_key(hand, 0)
    weights = base.distribution(key, hand, legal)
    values = np.array([3.0, 0.0, 0.0, 0.0])          # the first action is clearly best

    accumulator = nash.Accumulator()
    accumulator.observe(key, legal, values, weights, 1.0, float(values.max() - weights @ values))
    policy.step(accumulator, rate=1.0)

    served = policy.distribution(key, hand, legal)
    assert served[0] > weights[0], served
    assert served.sum() == pytest.approx(1.0)
    assert (served > 0).all(), 'a single step must not zero any action'


def test_cold_keys_keep_the_table_softmax():
    """Below `min_visits` the table's own estimate is better than a gradient on thin evidence."""
    played = np.zeros(cards.NUM_RANKS)
    played[[0, 4, 7, 11]] = [0.25, 0.25, 0.25, 0.25]

    class Cold(Warm):
        def support(self, key, legal):
            return np.full(len(legal), 2.0)          # 8 visits total, well under the threshold

    base = Cold(played)
    policy = nash.WeightPolicy(base, temperature=1.0, min_visits=100)
    hand = pegging.PeggingHand(dealer_ranks=[1, 2, 3, 5], non_dealer_ranks=[0, 4, 7, 11])
    legal = hand.legal_plays()
    key = policy_module.info_key(hand, 0)

    accumulator = nash.Accumulator()
    accumulator.observe(key, legal, np.array([3.0, 0.0, 0.0, 0.0]),
                        base.distribution(key, hand, legal), 1.0, 1.0)
    report = policy.step(accumulator, rate=1.0)
    assert report['cold'] == 1 and report['touched'] == 0
    assert policy.covered == 0
    assert policy.distribution(key, hand, legal) == pytest.approx(
        base.distribution(key, hand, legal))


def test_merging_accumulators_sums_them():
    key = policy_module.InfoKey(seat=0, count=0, own_ranks=(1, 2, 3, 4), pile_tail=(),
                                opp_cards_left=4, opp_said_go=False, flush_bucket=0)
    left, right = nash.Accumulator(), nash.Accumulator()
    for accumulator in (left, right):
        accumulator.observe(key, [1, 2], np.array([2.0, 0.0]), np.array([0.5, 0.5]), 1.0, 1.0)
    left.merge(right)
    assert left.reach[key] == pytest.approx(2.0)
    assert left.collected == pytest.approx(2.0)
    assert left.gradient[key][1] == pytest.approx(2 * 0.5 * 1.0)


def test_parallel_collection_reproduces_a_serial_run():
    """
    Splitting the work must not change the answer — neither the gap nor a single weight.

    Every entry in an `Accumulator` is an unnormalized reach-weighted sum, so pooling workers is
    addition; if it were an average, or if a worker's tree carried state across blocks, this is
    where it would show. The hands come from one generator up front, so the two runs really are
    the same hands in the same order.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    from version_3.src.stage2_pegging import policy as pol
    base = pol.TabularPolicy(temperature=7.0)

    serial_result, serial = nash.collect_seat(base, solution, NON_DEALER, hands=4, seed=4,
                                              workers=1)
    parallel_result, parallel = nash.collect_seat(base, solution, NON_DEALER, hands=4, seed=4,
                                                  workers=3)

    assert parallel_result.delta == pytest.approx(serial_result.delta, abs=1e-12)
    assert parallel.collected == pytest.approx(serial.collected, abs=1e-9)
    assert set(parallel.gradient) == set(serial.gradient)
    assert len(serial) > 20, 'the sample must actually reach some decisions'
    for key in serial.gradient:
        for name in ('gradient', 'regret', 'strategy', 'best'):
            assert getattr(parallel, name)[key] == pytest.approx(
                getattr(serial, name)[key], abs=1e-9), (name, key)
        assert parallel.reach[key] == pytest.approx(serial.reach[key], abs=1e-9)


# --------------------------------------------------------------------------------------
# regret matching and the frozen-tail solve
# --------------------------------------------------------------------------------------

def test_regret_matching_ignores_negative_regret_and_normalizes():
    played = np.zeros(cards.NUM_RANKS)
    played[[0, 4, 7, 11]] = 0.25
    base = Warm(played)
    hand = pegging.PeggingHand(dealer_ranks=[1, 2, 3, 5], non_dealer_ranks=[0, 4, 7, 11])
    legal = hand.legal_plays()
    key = policy_module.info_key(hand, 0)

    accumulator = nash.Accumulator()
    # values [4, 3, 0, -1] against a uniform policy: mean 1.5, so advantages [2.5, 1.5, -1.5,
    # -2.5] and exactly two actions carry positive regret
    accumulator.observe(key, legal, np.array([4.0, 3.0, 0.0, -1.0]),
                        base.distribution(key, hand, legal), 1.0, 2.5)
    served = nash.RegretMatchingPolicy(base, accumulator, 'current').distribution(
        key, hand, legal)
    assert served.sum() == pytest.approx(1.0)
    assert served[2] == pytest.approx(0.0), 'negative regret must not become probability'
    assert served[3] == pytest.approx(0.0)
    assert served[0] > served[1] > 0.0
    assert served[0] == pytest.approx(2.5 / 4.0) and served[1] == pytest.approx(1.5 / 4.0)


def test_regret_matching_falls_back_where_it_has_nothing():
    played = np.zeros(cards.NUM_RANKS)
    played[[0, 4, 7, 11]] = [0.4, 0.3, 0.2, 0.1]
    base = Warm(played)
    hand = pegging.PeggingHand(dealer_ranks=[1, 2, 3, 5], non_dealer_ranks=[0, 4, 7, 11])
    legal = hand.legal_plays()
    key = policy_module.info_key(hand, 0)
    policy = nash.RegretMatchingPolicy(base, nash.Accumulator(), 'current')
    assert policy.distribution(key, hand, legal) == pytest.approx(
        base.distribution(key, hand, legal))


def test_the_solver_only_ever_touches_the_frozen_depth():
    """
    The freeze is the premise of the whole solve: cards past `depth` must keep playing the base.

    If a key deeper than the window ever acquired a strategy, the continuation values would move
    underneath the opening and the problem would stop being the finite game it is claimed to be.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    base = policy_module.TabularPolicy(temperature=7.0)

    cumulative, history = nash.solve_opening(base, solution, hands=2, iterations=1, depth=2,
                                             seed=11, workers=1)
    assert len(history) == 1 and len(cumulative) > 0
    for key in cumulative.regret:
        played = br.MOVE_BUCKETS - len(key.own_ranks)
        assert played < 2, f'the solve reached card #{played + 1}, past the frozen boundary'


def test_mixedness_reports_a_pure_strategy_as_pure():
    key = policy_module.InfoKey(seat=0, count=0, own_ranks=(1, 2, 3, 4), pile_tail=(),
                                opp_cards_left=4, opp_said_go=False, flush_bucket=0)
    accumulator = nash.Accumulator()
    accumulator.strategy[key] = np.zeros(cards.NUM_RANKS)
    accumulator.strategy[key][1] = 1.0
    accumulator.regret[key] = np.zeros(cards.NUM_RANKS)
    report = nash.mixedness(accumulator)
    assert report['keys'] == 1
    assert report['mean_top'] == pytest.approx(1.0)
    assert report['pure_99'] == pytest.approx(1.0)
    assert report['mean_entropy'] == pytest.approx(0.0)

    accumulator.strategy[key][:] = 0.0
    accumulator.strategy[key][[1, 2]] = 0.5
    report = nash.mixedness(accumulator)
    assert report['mean_top'] == pytest.approx(0.5)
    assert report['pure_99'] == pytest.approx(0.0)
    assert report['mean_entropy'] == pytest.approx(np.log(2))


def test_legal_for_matches_the_search():
    key = policy_module.InfoKey(seat=0, count=25, own_ranks=(2, 5, 9, 11), pile_tail=(),
                                opp_cards_left=3, opp_said_go=False, flush_bucket=0)
    assert nash.legal_for(key) == br.legal_plays(key.own_ranks, key.count)
    assert all(key.count + cards.VALUES[rank] <= 31 for rank in nash.legal_for(key))


@pytest.mark.parametrize('plies', [1, 2, 4])
def test_a_ply_window_collects_only_the_first_cards_of_the_hand(plies):
    """
    `plies` cuts the hand differently from `depth`, and the difference is the point.

    `depth` counts our own cards, so a two-card window reaches play six; `plies` counts cards of
    the hand, so a two-ply window is the lead and the reply. A key's ply is recoverable from the
    key itself — both players' remaining counts are in it — so this checks the window directly
    rather than trusting the traversal.
    """
    rng = np.random.default_rng(5)
    mine, theirs = deal(rng)
    tree = pinned_tree(mine, theirs, DEALER)
    accumulator = nash.Accumulator()
    tree.collector = accumulator
    tree.collector_plies = plies
    tree.value(br.root_position(mine, DEALER), tree.initial_belief(mine, DEALER), DEALER, False)

    for key in accumulator.gradient:
        ply = 9 - len(key.own_ranks) - key.opp_cards_left
        assert 1 <= ply <= plies, f'ply window {plies} collected a play-#{ply} key'


def test_ply_bucketing_attributes_to_the_hands_card_not_ours():
    """
    With a ply window the δ₂ decomposition must be indexed by ply too, or the audit and the
    window would describe different partitions of the same hand.
    """
    rng = np.random.default_rng(6)
    mine, theirs = deal(rng)

    tree = pinned_tree(mine, theirs, DEALER)
    tree.collector = nash.Accumulator()
    tree.collector_plies = 8
    value, on_policy, by_ply = tree.value(
        br.root_position(mine, DEALER), tree.initial_belief(mine, DEALER), DEALER, False)

    assert len(by_ply) == br.REGRET_BUCKETS
    assert sum(by_ply) == pytest.approx(value - on_policy, abs=1e-9)
    # the dealer never acts on the first card of the hand; the non-dealer leads it
    assert by_ply[0] == pytest.approx(0.0)


def test_the_two_windows_disagree_and_the_ply_one_is_smaller():
    """A two-ply window must be a strict subset of a two-own-card window."""
    rng = np.random.default_rng(7)
    mine, theirs = deal(rng)

    def collected(plies, depth):
        tree = pinned_tree(mine, theirs, NON_DEALER)
        tree.collector = nash.Accumulator()
        tree.collector_plies = plies
        tree.collector_depth = depth
        tree.value(br.root_position(mine, NON_DEALER),
                   tree.initial_belief(mine, NON_DEALER), NON_DEALER, False)
        return set(tree.collector.gradient)

    by_ply = collected(2, 0)
    by_card = collected(0, 2)
    assert by_ply < by_card, 'the ply window should be strictly contained in the card window'


# --------------------------------------------------------------------------------------
# alternating minimax on an enumerated opening (DESIGN.md §6.9.4)
# --------------------------------------------------------------------------------------

def test_enumerated_weights_make_delta_two_an_exact_weighted_sum():
    """
    Enumeration visits a one-in-a-million holding as often as a common one, so averaging the
    gaps flat would re-weight the game to uniform-over-holdings and optimize the wrong thing.

    Also pins that the reported standard error becomes **zero** rather than small: the sum runs
    over the whole support, so there is no sampling left to be uncertain about.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    base = policy_module.TabularPolicy(temperature=7.0)

    subset, mass = br.enumerate_specs(
        solution['keep_dist'], NON_DEALER, solution['p_flush'],
        solution['keep_discard_dist'], limit=3)
    assert mass.std() > 0.01, 'the holdings must differ in weight for this to test anything'

    plain = br.best_response(base, solution['keep_dist'], NON_DEALER,
                             p_flush=solution['p_flush'],
                             keep_discard_dist=solution['keep_discard_dist'], specs=subset)
    weighted = br.best_response(base, solution['keep_dist'], NON_DEALER,
                                p_flush=solution['p_flush'],
                                keep_discard_dist=solution['keep_discard_dist'],
                                specs=subset, weights=mass)

    assert plain.gaps == pytest.approx(weighted.gaps), 'the gaps themselves must not change'
    assert weighted.delta == pytest.approx(float(mass @ plain.gaps))
    assert weighted.delta != pytest.approx(plain.delta, abs=1e-9), \
        'the holdings chosen are not equiprobable, so the two means must differ'
    assert weighted.stderr == 0.0
    assert plain.stderr > 0.0
    # the move decomposition is weighted the same way and still sums to the gap
    assert weighted.move_profile.sum() == pytest.approx(weighted.delta, abs=1e-9)


def test_weighting_scales_the_collected_regret_not_the_decomposition():
    """
    A holding's weight enters as root reach, which multiplies everything the collector
    accumulates and nothing the recursion returns. The decomposition must stay a per-hand
    conditional that sums to that hand's own gap, or §11.1.3's audit would silently become
    weighted while claiming not to be.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    base = policy_module.TabularPolicy(temperature=7.0)
    specs = br.enumerate_specs(solution['keep_dist'], DEALER, solution['p_flush'],
                               solution['keep_discard_dist'])[0][:4]

    results = {}
    for name, weights in (('unit', None), ('tenth', np.full(len(specs), 0.1))):
        acc = nash.Accumulator()
        out = br.best_response(base, solution['keep_dist'], DEALER,
                               p_flush=solution['p_flush'],
                               keep_discard_dist=solution['keep_discard_dist'],
                               specs=specs, weights=weights, collector=acc, collector_plies=2)
        results[name] = (out, acc)

    unit, tenth = results['unit'][1], results['tenth'][1]
    assert set(unit.gradient) == set(tenth.gradient)
    for key in unit.gradient:
        assert tenth.regret[key] == pytest.approx(0.1 * unit.regret[key], abs=1e-12)
        assert tenth.reach[key] == pytest.approx(0.1 * unit.reach[key], abs=1e-12)
    # per-hand gaps and their decompositions are untouched by the weighting
    assert results['tenth'][0].gaps == pytest.approx(results['unit'][0].gaps)
    assert results['tenth'][0].regret_by_move == pytest.approx(
        results['unit'][0].regret_by_move)


def test_a_frozen_seat_keeps_playing_the_base():
    """
    Alternation needs one side held still while the other moves, but both seats' strategies live
    in one accumulator — so the freeze has to be a serving filter, not a separate table.
    """
    played = np.zeros(cards.NUM_RANKS)
    played[[0, 4, 7, 11]] = 0.25
    base = Warm(played)
    hand = pegging.PeggingHand(dealer_ranks=[1, 2, 3, 5], non_dealer_ranks=[0, 4, 7, 11])
    legal = hand.legal_plays()
    key = policy_module.info_key(hand, 0)      # the non-dealer leads, so this is their key
    assert key.seat == NON_DEALER

    accumulator = nash.Accumulator()
    accumulator.observe(key, legal, np.array([4.0, 0.0, 0.0, 0.0]),
                        base.distribution(key, hand, legal), 1.0, 3.0)

    thawed = nash.RegretMatchingPolicy(base, accumulator, 'current', seats=(NON_DEALER,))
    frozen = nash.RegretMatchingPolicy(base, accumulator, 'current', seats=(DEALER,))
    assert thawed.distribution(key, hand, legal)[0] == pytest.approx(1.0)
    assert frozen.distribution(key, hand, legal) == pytest.approx(
        base.distribution(key, hand, legal))


@pytest.mark.slow
def test_the_enumerated_solver_reports_both_seats():
    """
    End to end, on the four most likely holdings a seat.

    Marked slow because it is a real search: even four holdings is six tree passes, and a
    dealer pass costs several times a non-dealer one. `limit` rather than `floor` sizes it,
    because no single holding carries 1% of the mass so a floor of 0.01 would keep nothing —
    an earlier version of this test used `floor=2e-3`, kept 128 holdings, and ran for a
    quarter of an hour.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    base = policy_module.TabularPolicy(temperature=7.0)

    cumulative, history = nash.solve_enumerated(
        base, solution, cycles=2, plies=2, workers=1, limit=4, prune=1e-3)
    assert all(row['stopped_early'] is False for row in history)
    assert len(history) == 2
    assert all(f'approx_{seat}' in row for row in history for seat in SEATS)
    # exact measurement only on the last cycle by default
    assert f'exact_{DEALER}' not in history[0] and f'exact_{DEALER}' in history[-1]

    assert len(cumulative) > 0
    assert {key.seat for key in cumulative.regret} == {DEALER, NON_DEALER}
    for key in cumulative.regret:
        assert 9 - len(key.own_ranks) - key.opp_cards_left <= 2, 'reached past the window'


def test_a_limit_keeps_the_likeliest_holdings_and_renormalizes():
    """`limit` is the sizing knob; `floor` is not, and the test above says why."""
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    full, full_weights = br.enumerate_specs(
        solution['keep_dist'], DEALER, solution['p_flush'], solution['keep_discard_dist'])
    small, small_weights = br.enumerate_specs(
        solution['keep_dist'], DEALER, solution['p_flush'], solution['keep_discard_dist'],
        limit=10)

    assert len(small) == 10
    assert small_weights.sum() == pytest.approx(1.0)
    assert list(small_weights) == sorted(small_weights, reverse=True)
    # they are the ten likeliest, in the same relative proportions as in the full set
    top = np.argsort(-full_weights)[:10]
    assert [small[i] for i in range(10)] == [full[i] for i in top]
    assert small_weights == pytest.approx(full_weights[top] / full_weights[top].sum())

    # a floor of 1% keeps nothing, which is the trap
    assert len(br.enumerate_specs(solution['keep_dist'], DEALER, solution['p_flush'],
                                  solution['keep_discard_dist'], floor=0.01)[0]) == 0


# --------------------------------------------------------------------------------------
# checkpointing and early stopping
# --------------------------------------------------------------------------------------

def sample_accumulator(seed=0):
    rng = np.random.default_rng(seed)
    accumulator = nash.Accumulator()
    for index in range(25):
        key = policy_module.InfoKey(
            seat=index % 2, count=int(rng.integers(0, 20)),
            own_ranks=tuple(sorted(int(r) for r in rng.integers(0, 13, size=3))),
            pile_tail=(int(rng.integers(0, 13)),), opp_cards_left=int(rng.integers(1, 5)),
            opp_said_go=bool(index % 3), flush_bucket=index % 2)
        legal = sorted(set(key.own_ranks))
        accumulator.observe(key, legal, rng.normal(size=len(legal)),
                            np.full(len(legal), 1.0 / len(legal)), float(rng.random()),
                            float(rng.random()))
    return accumulator


def test_a_checkpoint_round_trips_exactly(tmp_path):
    """Every accumulator field must survive, or a resumed run silently continues from less."""
    accumulator = sample_accumulator()
    history = [{'cycle': 0, 'approx_0': 0.21, 'approx_1': 0.19, 'drift': 0.4,
                'stalled': 0, 'keys': 25, 'stopped_early': False, 'seconds': 1.5}]
    config = {'plies': 2, 'prune': 1e-3, 'mode': 'current'}

    path = tmp_path / 'run.npz'
    nash.save_checkpoint(path, accumulator, history, config)
    restored, restored_history, restored_config = nash.load_checkpoint(path)

    assert restored_config == config
    assert restored_history == history
    assert set(restored.gradient) == set(accumulator.gradient)
    assert restored.collected == pytest.approx(accumulator.collected)
    for key in accumulator.gradient:
        for name in ('gradient', 'regret', 'strategy', 'best'):
            assert getattr(restored, name)[key] == pytest.approx(
                getattr(accumulator, name)[key])
        assert restored.reach[key] == pytest.approx(accumulator.reach[key])


def test_loading_a_missing_checkpoint_returns_none(tmp_path):
    assert nash.load_checkpoint(tmp_path / 'absent.npz') is None


def test_a_checkpoint_write_does_not_destroy_the_previous_one(tmp_path):
    """
    The failure this exists for is a crash, so a crash *during* a write must not lose the last
    good snapshot. The write goes to a temp file and is renamed, which is atomic on one
    filesystem — this checks the temp file is where the partial state lives and the real path
    is untouched until the rename.
    """
    path = tmp_path / 'run.npz'
    nash.save_checkpoint(path, sample_accumulator(1), [{'cycle': 0}], {'plies': 2})
    first = path.read_bytes()

    partial = path.with_suffix(path.suffix + '.tmp')
    partial.write_bytes(b'garbage, as if a crash left it')
    assert path.read_bytes() == first, 'the live checkpoint must be untouched'
    assert nash.load_checkpoint(path)[1] == [{'cycle': 0}]

    nash.save_checkpoint(path, sample_accumulator(2), [{'cycle': 1}], {'plies': 2})
    assert nash.load_checkpoint(path)[1] == [{'cycle': 1}]
    assert not partial.exists(), 'the rename should have consumed the temp file'


def test_resuming_with_a_different_configuration_raises(tmp_path):
    """
    Continuing one solve with another's settings would blend two different games and produce a
    number that looks fine. Better to refuse.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    base = policy_module.TabularPolicy(temperature=7.0)

    path = tmp_path / 'run.npz'
    nash.save_checkpoint(path, sample_accumulator(), [{'cycle': 0}],
                         {'plies': 99, 'prune': 0.5, 'measure_prune': 0.5, 'mode': 'current',
                          'floor': 0.0, 'limit': None, 'base': 'nonsense:0'})
    with pytest.raises(ValueError, match='different configuration'):
        nash.solve_enumerated(base, solution, cycles=1, limit=1, checkpoint=path)


def test_early_stopping_triggers_on_a_plateau_and_still_measures_exactly():
    """
    A stalled run should stop, and the cycle it stops on must carry the exact measurement —
    otherwise stopping early would leave the answer only approximately known.
    """
    rows = []

    class Plateau:
        """Stands in for the search: the gap never improves, so patience must run out."""
        def __init__(self):
            self.calls = 0

        def __call__(self, *args, **kwargs):
            self.calls += 1
            return None

    # exercised through the real driver on a one-holding problem, which is cheap
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    base = policy_module.TabularPolicy(temperature=7.0)

    _, history = nash.solve_enumerated(
        base, solution, cycles=12, plies=1, limit=1, workers=1, prune=1e-2,
        tolerance=1e9, patience=2, report=lambda row, _: rows.append(row))

    assert len(history) < 12, 'a huge tolerance must trip the plateau detector immediately'
    assert history[-1]['stopped_early'] is True
    assert history[-1]['stalled'] >= 2
    assert f'exact_{DEALER}' in history[-1] and f'exact_{NON_DEALER}' in history[-1]
    assert all('drift' in row for row in history)


@pytest.mark.slow
def test_a_resumed_run_is_identical_to_an_uninterrupted_one(tmp_path):
    """
    The claim checkpointing rests on, asserted rather than assumed.

    With holdings enumerated and `particles` unset there is no random draw anywhere in a pass,
    so resuming is exact rather than approximate: every accumulator cell must match a run that
    was never interrupted. If it did not, a recovered run would quietly be a different solve.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    base = policy_module.TabularPolicy(temperature=7.0)
    settings = dict(plies=2, limit=2, workers=1, prune=1e-2)

    straight, straight_history = nash.solve_enumerated(base, solution, cycles=2, **settings)

    path = tmp_path / 'run.npz'
    nash.solve_enumerated(base, solution, cycles=1, checkpoint=path, **settings)
    assert len(nash.load_checkpoint(path)[1]) == 1, 'one cycle should be on disk'
    resumed, resumed_history = nash.solve_enumerated(
        base, solution, cycles=2, checkpoint=path, **settings)

    assert len(resumed_history) == 2
    assert [row['cycle'] for row in resumed_history] == [0, 1]
    assert set(resumed.gradient) == set(straight.gradient)
    assert resumed.collected == pytest.approx(straight.collected)
    for key in straight.gradient:
        for name in ('gradient', 'regret', 'strategy', 'best'):
            assert getattr(resumed, name)[key] == pytest.approx(
                getattr(straight, name)[key], abs=1e-12), (name, key)
    for left, right in zip(straight_history, resumed_history):
        for field in ('approx_0', 'approx_1', 'keys'):
            assert left[field] == pytest.approx(right[field]), field


@pytest.mark.slow
def test_resuming_a_finished_run_does_no_further_work(tmp_path):
    """Asking for the same number of cycles again must be a no-op, not another pass."""
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    base = policy_module.TabularPolicy(temperature=7.0)
    path = tmp_path / 'run.npz'
    settings = dict(plies=1, limit=1, workers=1, prune=1e-2)

    nash.solve_enumerated(base, solution, cycles=1, checkpoint=path, **settings)
    import time
    started = time.perf_counter()
    _, history = nash.solve_enumerated(base, solution, cycles=1, checkpoint=path, **settings)
    assert len(history) == 1
    assert time.perf_counter() - started < 2.0, 'it re-ran the cycle instead of resuming'


@pytest.mark.slow
def test_alternating_and_simultaneous_differ_and_both_stay_in_window(tmp_path):
    """
    The two update orders must actually be different computations, not a flag that does nothing.

    Simultaneous collects both seats against one policy; alternating folds the first seat's
    regrets in before the second moves, so the second seat is best-responding to something the
    other run never showed it. Their accumulators therefore cannot match.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    base = policy_module.TabularPolicy(temperature=7.0)
    settings = dict(cycles=2, plies=2, limit=2, workers=1, prune=1e-2)

    together, _ = nash.solve_enumerated(base, solution, alternating=False, **settings)
    apart, _ = nash.solve_enumerated(base, solution, alternating=True, **settings)

    assert set(together.regret) == set(apart.regret), 'the same window, either way'
    differences = [key for key in together.regret
                   if not np.allclose(together.regret[key], apart.regret[key], atol=1e-9)]
    assert differences, 'the two orders produced identical regrets; the flag is not wired'
    for key in together.regret:
        assert 9 - len(key.own_ranks) - key.opp_cards_left <= 2


# --------------------------------------------------------------------------------------
# packed storage and a bounded cache, for the six-ply window
# --------------------------------------------------------------------------------------

def observed_keys(rng, count):
    out = []
    for index in range(count):
        held = tuple(sorted(int(r) for r in rng.integers(0, 13, size=4)))
        key = policy_module.InfoKey(
            seat=index % 2, count=int(rng.integers(0, 16)), own_ranks=held,
            pile_tail=(int(rng.integers(0, 13)),), opp_cards_left=int(rng.integers(1, 5)),
            opp_said_go=False, flush_bucket=index % 2)
        legal = br.legal_plays(key.own_ranks, key.count)
        if len(legal) >= 2:
            out.append((key, legal))
    return out


def test_the_packed_accumulator_matches_the_dict_one():
    """
    `FlatAccumulator` exists only to hold the same numbers in less memory, so it has to hold
    exactly the same numbers. Compared through the shared read interface, which is what the
    policy and the reporters actually use.
    """
    rng = np.random.default_rng(3)
    dicts, packed = nash.Accumulator(), nash.FlatAccumulator(capacity=1 << 12)
    for key, legal in observed_keys(rng, 200):
        values = rng.normal(size=len(legal))
        weights = rng.random(len(legal))
        weights = weights / weights.sum()
        reach, local = float(rng.random()), float(rng.random())
        dicts.observe(key, legal, values, weights, reach, local)
        packed.observe(key, legal, values, weights, reach, local)

    assert len(packed) == len(dicts)
    assert packed.collected == pytest.approx(dicts.collected)
    for key, row, legal in dicts.rows('regret'):
        for which in ('gradient', 'regret', 'strategy', 'best'):
            assert packed.mass_for(key, legal, which) == pytest.approx(
                dicts.mass_for(key, legal, which), rel=1e-5, abs=1e-7), which
        assert packed.weight_of(key) == pytest.approx(dicts.weight_of(key))


def test_the_packed_accumulator_is_far_smaller_per_key():
    """Four float32 columns and a key, against thirteen float64 columns in a dict of objects."""
    packed = nash.FlatAccumulator(capacity=1 << 14)
    per_slot = packed.nbytes() / packed.capacity
    assert per_slot == pytest.approx(8 + 4 * 4 * 4 + 8)      # key + four arrays + reach
    assert per_slot < 100, f'{per_slot} bytes a slot is not the point of this class'


def test_the_packed_accumulator_survives_growth():
    rng = np.random.default_rng(4)
    packed = nash.FlatAccumulator(capacity=1 << 6)
    entries = observed_keys(rng, 400)
    for key, legal in entries:
        packed.observe(key, legal, np.ones(len(legal)), np.full(len(legal), 1.0 / len(legal)),
                       1.0, 0.0)
    assert packed.capacity > (1 << 6), 'it should have grown'
    assert len(packed) == len({key for key, _ in entries})
    for key, legal in entries:
        assert packed.mass_for(key, legal, 'strategy') is not None


def test_merging_a_dict_pass_into_packed_storage():
    """A pass collects into dicts and pools into packed storage; the sums must survive."""
    rng = np.random.default_rng(5)
    left, right = nash.Accumulator(), nash.Accumulator()
    for key, legal in observed_keys(rng, 60):
        for accumulator in (left, right):
            accumulator.observe(key, legal, rng.normal(size=len(legal)),
                                np.full(len(legal), 1.0 / len(legal)), 0.5, 0.1)
    pooled_dict = nash.Accumulator()
    pooled_dict.merge(left)
    pooled_dict.merge(right)

    pooled_flat = nash.FlatAccumulator(capacity=1 << 12)
    pooled_flat.merge(left)
    pooled_flat.merge(right)

    assert len(pooled_flat) == len(pooled_dict)
    for key, row, legal in pooled_dict.rows('regret'):
        assert pooled_flat.mass_for(key, legal, 'regret') == pytest.approx(row, rel=1e-5,
                                                                          abs=1e-7)


def test_a_bounded_tail_cache_stays_bounded_and_still_answers():
    """
    The unbounded cache reached 9.3 GB and stalled a run (§6.9.5). Bounded, it must never exceed
    two generations of the limit — and must still return the *same* values, since eviction may
    only cost time, never correctness.
    """
    rng = np.random.default_rng(6)
    mine, theirs = deal(rng)

    exact = pinned_tree(mine, theirs, DEALER)
    exact.frozen_ply = 2
    reference = exact.value(br.root_position(mine, DEALER),
                            exact.initial_belief(mine, DEALER), DEALER, False)

    tight = pinned_tree(mine, theirs, DEALER)
    tight.frozen_ply = 2
    tight.tail_limit = 50
    for _ in range(3):
        got = tight.value(br.root_position(mine, DEALER),
                          tight.initial_belief(mine, DEALER), DEALER, False)
        assert got[0] == pytest.approx(reference[0], abs=1e-9)
        assert got[1] == pytest.approx(reference[1], abs=1e-9)
        assert len(tight.tail_cache) <= 50, 'the hot generation exceeded its limit'
        assert len(tight._tail_cold) <= 50, 'the cold generation exceeded its limit'


def test_a_packed_checkpoint_round_trips(tmp_path):
    """Packed storage needs its own serialization, and a resumed six-ply run rests on it."""
    rng = np.random.default_rng(11)
    packed = nash.FlatAccumulator(capacity=1 << 10)
    for key, legal in observed_keys(rng, 120):
        packed.observe(key, legal, rng.normal(size=len(legal)),
                       np.full(len(legal), 1.0 / len(legal)), float(rng.random()), 0.2)

    path = tmp_path / 'packed.npz'
    nash.save_checkpoint(path, packed, [{'cycle': 3}], {'packed': True})
    restored, history, config = nash.load_checkpoint(path)

    assert isinstance(restored, nash.FlatAccumulator)
    assert history == [{'cycle': 3}] and config == {'packed': True}
    assert len(restored) == len(packed)
    assert restored.collected == pytest.approx(packed.collected)
    for key, row, legal in packed.rows('regret'):
        for which in ('gradient', 'regret', 'strategy', 'best'):
            assert restored.mass_for(key, legal, which) == pytest.approx(
                packed.mass_for(key, legal, which)), which
        assert restored.weight_of(key) == pytest.approx(packed.weight_of(key))


def test_freezing_collapses_the_tree_and_stays_close():
    """
    §6.9.7's freeze takes a node the policy has already decided and plays that move outright, so
    the search evaluates one child instead of every legal action. Two things must hold: the tree
    really shrinks — otherwise it buys nothing, which is what an earlier version that skipped
    only the *update* did — and the gap it returns stays close, since a decided node is one the
    policy was nearly always going to play that way anyway.
    """
    rng = np.random.default_rng(23)
    mine, theirs = deal(rng)
    sharp = policy_module.TabularPolicy(temperature=25.0)

    plain = pinned_tree(mine, theirs, DEALER, sharp)
    exact = plain.value(br.root_position(mine, DEALER),
                        plain.initial_belief(mine, DEALER), DEALER, False)

    frozen = pinned_tree(mine, theirs, DEALER, sharp)
    frozen.freeze_alpha = 1e-2
    approx = frozen.value(br.root_position(mine, DEALER),
                          frozen.initial_belief(mine, DEALER), DEALER, False)

    assert frozen.frozen_nodes > 0, 'nothing was frozen; the test proves nothing'
    assert frozen.nodes < plain.nodes, 'the freeze did not shrink the tree'
    # a decided node is one the policy plays that way almost always, so the value moves little
    assert approx[1] == pytest.approx(exact[1], abs=0.25)


def test_freezing_is_exact_when_nothing_is_decided():
    """With alpha at zero the freeze must be a no-op, to the last bit."""
    rng = np.random.default_rng(24)
    mine, theirs = deal(rng)
    policy = policy_module.TabularPolicy(temperature=7.0)

    plain = pinned_tree(mine, theirs, NON_DEALER, policy)
    left = plain.value(br.root_position(mine, NON_DEALER),
                       plain.initial_belief(mine, NON_DEALER), NON_DEALER, False)

    off = pinned_tree(mine, theirs, NON_DEALER, policy)
    off.freeze_alpha = 0.0
    right = off.value(br.root_position(mine, NON_DEALER),
                      off.initial_belief(mine, NON_DEALER), NON_DEALER, False)

    assert off.frozen_nodes == 0 and off.frozen_branches == 0
    assert right[0] == pytest.approx(left[0], abs=1e-12)
    assert right[1] == pytest.approx(left[1], abs=1e-12)
    assert off.nodes == plain.nodes


def test_a_total_freeze_makes_the_policy_play_its_argmax():
    """
    At alpha = 1 every node is 'decided', so the policy side collapses to its own best move
    everywhere — which is exactly the argmax policy, and its value must match one.
    """
    rng = np.random.default_rng(25)
    mine, theirs = deal(rng)
    policy = policy_module.TabularPolicy(temperature=7.0)

    greedy = pinned_tree(mine, theirs, DEALER, policy_module.TabularPolicy(temperature=1e6))
    reference = greedy.value(br.root_position(mine, DEALER),
                             greedy.initial_belief(mine, DEALER), DEALER, False)[1]

    frozen = pinned_tree(mine, theirs, DEALER, policy)
    frozen.freeze_alpha = 1.0
    collapsed = frozen.value(br.root_position(mine, DEALER),
                             frozen.initial_belief(mine, DEALER), DEALER, False)[1]
    assert collapsed == pytest.approx(reference, abs=1e-9)
    assert frozen.nodes < greedy.nodes, 'collapsing should also cost fewer nodes'

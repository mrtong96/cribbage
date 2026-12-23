"""
Parity between the compiled episode player and the interpreted one (DESIGN.md §10.2).

`fast.py` is a **second implementation of the pegging rules**, which is the failure this project
has hit more than any other: a closed-form endgame that hard-coded `opp_said_go`, a display that
invented suits, a ladder index that skipped its miss check. Every one produced plausible output.

So the kernel is checked against the interpreter at four levels — scoring, the prior, the key,
and whole episodes move by move — rather than on final scores, where two different rule sets can
easily agree by luck.
"""
import numpy as np
import pytest

from version_3.src.core import cards, pegging
from version_3.src.core.seats import DEALER, NON_DEALER
from version_3.src.stage2_pegging import env, fast, learner
from version_3.src.stage2_pegging import policy as policy_module

pytestmark = pytest.mark.skipif(not fast.HAVE_NUMBA, reason='numba not installed')


def grid_of(temperature):
    """`play_batch` takes a (2, 4) sharpness grid; a flat policy is that grid repeated."""
    return np.full((2, fast.MOVE_CARDS), float(temperature))


def random_hands(rng, count):
    deck = np.array([int(c) & 0xF for c in cards.get_deck()])
    dealer = np.empty((count, 4), dtype=np.int64)
    pone = np.empty((count, 4), dtype=np.int64)
    for index in range(count):
        shuffled = rng.permutation(deck)
        dealer[index] = np.sort(shuffled[:4])
        pone[index] = np.sort(shuffled[4:8])
    return dealer, pone


# --------------------------------------------------------------------------------------
# the primitives
# --------------------------------------------------------------------------------------

def test_the_kernel_scores_a_pile_exactly_as_the_rules_do():
    rng = np.random.default_rng(0)
    pile = np.zeros(9, dtype=np.int64)
    for _ in range(4000):
        length = int(rng.integers(1, 8))
        ranks = rng.integers(0, cards.NUM_RANKS, size=length)
        pile[:length] = ranks
        count = int(sum(int(cards.VALUES[r]) for r in ranks))
        assert fast._score_play(pile, length, count) == \
            pegging.score_play(list(ranks), count), list(ranks)


def test_the_kernel_reproduces_the_heuristic_prior():
    """
    `preferences_simple` is thirty lines of cribbage and the best prior measured (§6.8.09), so
    a kernel that drifted from it would quietly change what the table converges to.
    """
    rng = np.random.default_rng(1)
    pile = np.zeros(9, dtype=np.int64)
    for _ in range(3000):
        length = int(rng.integers(0, 4))
        pile[:length] = rng.integers(0, cards.NUM_RANKS, size=length)
        count = int(sum(int(cards.VALUES[r]) for r in pile[:length]))
        if count > 24:
            continue
        rank = int(rng.integers(0, cards.NUM_RANKS))
        if count + int(cards.VALUES[rank]) > pegging.MAX_COUNT:
            continue

        class Shim:
            pass
        shim = Shim()
        shim.count = count
        shim.pile = [int(r) for r in pile[:length]]
        expected = policy_module.preferences_simple(shim, [rank])[0]
        assert fast._prior_simple(pile.copy(), length, count, rank) == pytest.approx(expected)


def test_the_kernel_packs_the_same_key():
    rng = np.random.default_rng(2)
    own = np.zeros(4, dtype=np.int64)
    tail = np.zeros(4, dtype=np.int64)
    for _ in range(3000):
        own_length = int(rng.integers(1, 5))
        tail_length = int(rng.integers(0, 5))
        own[:own_length] = np.sort(rng.integers(0, cards.NUM_RANKS, size=own_length))
        tail[:tail_length] = rng.integers(0, cards.NUM_RANKS, size=tail_length)
        seat = int(rng.integers(2))
        count = int(rng.integers(31))
        opp_left = int(rng.integers(5))
        opp_go = int(rng.integers(2))

        key = policy_module.InfoKey(
            seat=seat, count=count,
            own_ranks=tuple(int(r) for r in own[:own_length]),
            pile_tail=tuple(int(r) for r in tail[:tail_length]),
            opp_cards_left=opp_left, opp_said_go=bool(opp_go), flush_bucket=0)
        assert fast._info_key(seat, count, own, own_length, tail, tail_length,
                              opp_left, opp_go, 0) == policy_module.encode_key(key) + 1


# --------------------------------------------------------------------------------------
# the flat table
# --------------------------------------------------------------------------------------

def test_the_flat_table_survives_growth():
    table = fast.FlatTable(1 << 6)
    keys = [int(k) for k in np.random.default_rng(0).choice(10 ** 9, size=500, replace=False)]
    for index, key in enumerate(keys):
        slot = table.slot(key + 1, insert=True)
        table.totals[slot, 0] = index
    assert len(table) == len(keys)
    for index, key in enumerate(keys):
        slot = table.slot(key + 1)
        assert slot >= 0, 'a key was lost by a rehash'
        assert table.totals[slot, 0] == index, 'a value moved to the wrong slot'


def test_the_flat_table_is_smaller_per_entry_than_the_dict():
    """
    40 bytes a slot — memory, not time, is what stops a long run (§6.8.0).

    Measured on a real table, the thirteen-column layout spent 79% of every slot on ranks the
    key says are not in hand, and 3.5% of a live key's 677 bytes on data. Four columns of
    float32/uint32 is the same information in 40.
    """
    table = fast.FlatTable(1 << 12)
    assert table.nbytes() / table.capacity == pytest.approx(8 + 4 * 4 + 4 * 4)
    assert table.totals.dtype == np.float32 and table.counts.dtype == np.uint32


# --------------------------------------------------------------------------------------
# whole episodes, move by move
# --------------------------------------------------------------------------------------

class Scripted:
    """Feeds the interpreter the same uniform draws the kernel cycles through."""

    def __init__(self, draws):
        self.draws = draws
        self.index = 0

    def random(self):
        value = self.draws[self.index % len(self.draws)]
        self.index += 1
        return value


def test_a_fresh_table_plays_identical_episodes():
    """
    With no data anywhere, both sides are the pure heuristic prior — so any disagreement is a
    rules or sampling difference, isolated from the table.
    """
    rng = np.random.default_rng(5)
    count = 400
    dealer, pone = random_hands(rng, count)
    draws = rng.random(64)
    table = fast.FlatTable(1 << 12)

    out_points = np.zeros((count, 2), dtype=np.int64)
    out_keys = np.zeros(count * 8, dtype=np.int64)
    out_actions = np.zeros(count * 8, dtype=np.int64)
    out_seats = np.zeros(count * 8, dtype=np.int64)
    out_returns = np.zeros(count * 8, dtype=np.float64)
    out_lengths = np.zeros(count, dtype=np.int64)
    fast.play_batch(*fast.no_base(),
                    table.keys, table.totals, table.counts, table.mask,
                    dealer, pone, np.zeros((count, 2), dtype=np.int64), draws,
                    5.0, grid_of(1.0), out_points, out_keys, out_actions, out_seats,
                    out_returns, out_lengths, table.used, table.limit, False)

    policy = policy_module.TabularPolicy()
    stream = Scripted(draws)
    for game in range(count):
        hand = pegging.PeggingHand(dealer_ranks=list(dealer[game]),
                                   non_dealer_ranks=list(pone[game]))
        actions, keys, seats = [], [], []
        while not hand.is_done:
            legal = hand.legal_plays()
            if len(legal) > 1:
                key = policy_module.info_key(hand, 0)
                action = policy.sample(key, hand, legal, stream)
                keys.append(policy_module.encode_key(key) + 1)
                actions.append(action)
                seats.append(hand.to_act)
            else:
                action = legal[0]
            hand.play(action)

        base = game * 8
        recorded = int(out_lengths[game])
        assert tuple(hand.points) == tuple(out_points[game]), f'points differ on game {game}'
        assert recorded == len(actions), f'decision count differs on game {game}'
        assert list(out_actions[base:base + recorded]) == actions, f'plays differ, game {game}'
        assert list(out_keys[base:base + recorded]) == keys, f'keys differ, game {game}'
        assert list(out_seats[base:base + recorded]) == seats, f'seats differ, game {game}'


def test_a_trained_table_plays_identical_episodes(tmp_path):
    """The same check with real data in the table, so the blend and the probe are exercised."""
    from version_3.src.core.tables import model_dir
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])
    policy = policy_module.TabularPolicy()
    learner.train(sampler, 20_000, learner_policy=policy, rng=np.random.default_rng(0))

    table = fast.FlatTable.from_policy(policy, capacity=1 << 18)

    rng = np.random.default_rng(9)
    count = 300
    dealer, pone = random_hands(rng, count)
    draws = rng.random(64)
    out_points = np.zeros((count, 2), dtype=np.int64)
    out_keys = np.zeros(count * 8, dtype=np.int64)
    out_actions = np.zeros(count * 8, dtype=np.int64)
    out_seats = np.zeros(count * 8, dtype=np.int64)
    out_returns = np.zeros(count * 8, dtype=np.float64)
    out_lengths = np.zeros(count, dtype=np.int64)
    fast.play_batch(*fast.no_base(),
                    table.keys, table.totals, table.counts, table.mask,
                    dealer, pone, np.zeros((count, 2), dtype=np.int64), draws,
                    policy.prior_strength, grid_of(policy.temperature), out_points, out_keys,
                    out_actions, out_seats, out_returns, out_lengths,
                    table.used, table.limit, False)

    stream = Scripted(draws)
    mismatched = 0
    for game in range(count):
        hand = pegging.PeggingHand(dealer_ranks=list(dealer[game]),
                                   non_dealer_ranks=list(pone[game]))
        actions, returns_seats, event_marks = [], [], []
        while not hand.is_done:
            legal = hand.legal_plays()
            if len(legal) > 1:
                key = policy_module.info_key(hand, 0)
                action = policy.sample(key, hand, legal, stream)
                actions.append(action)
                returns_seats.append(hand.to_act)
                event_marks.append(len(hand.events))
            else:
                action = legal[0]
            hand.play(action)

        base = game * 8
        recorded = int(out_lengths[game])
        if tuple(hand.points) != tuple(out_points[game]) or \
                list(out_actions[base:base + recorded]) != actions:
            mismatched += 1
            continue

        decisions = [env.Decision(None, seat, action, mark, 2)
                     for seat, action, mark in zip(returns_seats, actions, event_marks)]
        expected = env.suffix_differentials(hand, decisions)
        assert list(out_returns[base:base + recorded]) == pytest.approx(expected), \
            f'returns differ on game {game}'

    assert mismatched == 0, f'{mismatched}/{count} games diverged with a trained table'


def test_learning_in_the_kernel_matches_learning_in_the_interpreter():
    """
    The play path being identical says nothing about the *writes*.

    This is the check that matters for a trainer: the kernel inserts keys and accumulates
    returns itself, and because both sides apply a hand's updates before the next hand starts,
    every later decision is made against a table the update path built. A single misplaced
    increment would compound across a thousand hands rather than cancel, and the two tables are
    compared cell by cell at the end.
    """
    rng = np.random.default_rng(17)
    count = 1000
    dealer, pone = random_hands(rng, count)
    draws = rng.random(64)

    table = fast.FlatTable(1 << 16)
    out_points = np.zeros((count, 2), dtype=np.int64)
    out_keys = np.zeros(count * 8, dtype=np.int64)
    out_actions = np.zeros(count * 8, dtype=np.int64)
    out_seats = np.zeros(count * 8, dtype=np.int64)
    out_returns = np.zeros(count * 8, dtype=np.float64)
    out_lengths = np.zeros(count, dtype=np.int64)
    policy = policy_module.TabularPolicy()
    fast.play_batch(*fast.no_base(),
                    table.keys, table.totals, table.counts, table.mask,
                    dealer, pone, np.zeros((count, 2), dtype=np.int64), draws,
                    policy.prior_strength, grid_of(policy.temperature), out_points, out_keys,
                    out_actions, out_seats, out_returns, out_lengths,
                    table.used, table.limit, True)
    assert out_lengths.min() >= 0, 'the table filled; the test needs a bigger one'

    stream = Scripted(draws)
    for game in range(count):
        hand = pegging.PeggingHand(dealer_ranks=list(dealer[game]),
                                   non_dealer_ranks=list(pone[game]))
        keys, decisions = [], []
        while not hand.is_done:
            legal = hand.legal_plays()
            if len(legal) > 1:
                key = policy_module.info_key(hand, 0)
                action = policy.sample(key, hand, legal, stream)
                keys.append(key)
                decisions.append(env.Decision(key, hand.to_act, action, len(hand.events), 2))
            else:
                action = legal[0]
            hand.play(action)
        for key, decision, value in zip(keys, decisions,
                                        env.suffix_differentials(hand, decisions)):
            policy.update(key, decision.action, value)

    assert len(table) == len(policy.totals), 'different numbers of information sets'
    # compared through `to_policy`, which expands the four columns back to thirteen by the
    # inverse of `_column_of` — so this checks the compaction round-trips as well as the sums
    expanded = table.to_policy()
    assert set(expanded.totals) == set(policy.totals)
    for key, totals in policy.totals.items():
        assert expanded.totals[key] == pytest.approx(totals, rel=1e-6), \
            f'totals differ for {key}'
        assert expanded.counts[key] == pytest.approx(policy.counts[key]), \
            f'counts differ for {key}'


def test_block_sampling_draws_the_same_distribution_as_one_at_a_time():
    """
    `sample_arrays` is a second implementation of the deal prior, so it needs the same
    suspicion as the second implementation of the rules.

    It cannot be compared draw for draw — it consumes the random stream in a different order by
    construction — so it is compared as a distribution: the marginal over keeps per seat, and
    the feasibility invariant that no rank appears five times, which is the whole reason the
    rejection loop exists.
    """
    from version_3.src.core import cards
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])

    count = 200_000
    dealer, pone, flush = sampler.sample_arrays(np.random.default_rng(3), count)
    assert dealer.shape == (count, 4) and flush.shape == (count, 2)

    # the invariant the rejection loop enforces
    both = np.concatenate([dealer, pone], axis=1)
    occupancy = np.zeros((count, cards.NUM_RANKS), dtype=np.int64)
    np.add.at(occupancy, (np.arange(count)[:, None], both), 1)
    assert occupancy.max() <= 4, 'a deal used a rank five times'

    # marginal rank frequency per seat, against the scalar sampler
    rng = np.random.default_rng(4)
    scalar = np.array([sampler.sample(rng).ranks for _ in range(20_000)])
    for seat, block in ((DEALER, dealer), (NON_DEALER, pone)):
        fast_freq = np.bincount(block.ravel(), minlength=13) / block.size
        slow_freq = np.bincount(scalar[:, seat].ravel(), minlength=13) / scalar[:, seat].size
        assert np.abs(fast_freq - slow_freq).max() < 0.01, \
            f'seat {seat} rank marginals differ: {fast_freq - slow_freq}'


def test_the_kernel_sampler_draws_the_same_distribution_as_numpy():
    """
    A third implementation of the deal prior, and the one with no reference to compare against
    draw for draw — so it is compared as a distribution, per seat.

    Per seat is the point. The first version of this kernel wrote seat 0 into the dealer's
    output, and every hand it produced was legal, feasible and drawn from a real distribution —
    just the wrong seat's. It showed up here as a 0.027 shift in the rank marginals and nowhere
    else.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])
    kernel = fast.KernelSampler(sampler)

    count = 200_000
    rng = np.random.default_rng(21)
    dealer = np.zeros((count, 4), dtype=np.int64)
    pone = np.zeros((count, 4), dtype=np.int64)
    flush = np.zeros((count, 2), dtype=np.int64)
    kernel.fill(rng, dealer, pone, flush)

    reference = sampler.sample_arrays(np.random.default_rng(22), count)
    for seat, block, other in ((DEALER, dealer, reference[0]), (NON_DEALER, pone, reference[1])):
        mine = np.bincount(block.ravel(), minlength=13) / block.size
        theirs = np.bincount(other.ravel(), minlength=13) / other.size
        assert np.abs(mine - theirs).max() < 0.005, \
            f'seat {seat} rank marginals differ by {np.abs(mine - theirs).max():.4f}'

    assert np.abs(flush.mean(axis=0) - reference[2].mean(axis=0)).max() < 0.005
    both = np.concatenate([dealer, pone], axis=1)
    occupancy = np.zeros((count, 13), dtype=np.int64)
    np.add.at(occupancy, (np.arange(count)[:, None], both), 1)
    assert occupancy.max() <= 4, 'the rejection loop let a fifth card of a rank through'


def test_merging_tables_pools_their_experience_exactly():
    """
    Merging is what any multiprocessing design rests on, so it has to be exact rather than
    close: every-visit Monte Carlo stores a sum and a count, and pooling is adding both.

    Checked against the ground truth — one table trained on both halves of the same deals in
    one pass must equal two tables trained on a half each and merged.
    """
    rng = np.random.default_rng(31)
    count = 600
    dealer, pone = random_hands(rng, count)
    draws = rng.random(count * fast.MAX_DECISIONS)
    policy = policy_module.TabularPolicy()

    def play(rows_dealer, rows_pone, stream, table):
        size = len(rows_dealer)
        buffers = fast.Buffers(size)
        fast.play_batch(*fast.no_base(),
                        table.keys, table.totals, table.counts, table.mask,
                        rows_dealer, rows_pone, np.zeros((size, 2), dtype=np.int64),
                        stream, policy.prior_strength, grid_of(policy.temperature),
                        buffers.points, buffers.keys, buffers.actions, buffers.seats,
                        buffers.returns, buffers.lengths, table.used, table.limit, True)
        return table

    half = count // 2
    left = play(dealer[:half], pone[:half], draws[:half * fast.MAX_DECISIONS],
                fast.FlatTable(1 << 13))
    right = play(dealer[half:], pone[half:], draws[half * fast.MAX_DECISIONS:],
                 fast.FlatTable(1 << 13))
    left.merge(right)

    # the same episodes, but each half played against a table that already held the other's
    # data, would diverge -- so the ground truth is the two halves played independently
    check = play(dealer[:half], pone[:half], draws[:half * fast.MAX_DECISIONS],
                 fast.FlatTable(1 << 13))
    second = play(dealer[half:], pone[half:], draws[half * fast.MAX_DECISIONS:],
                  fast.FlatTable(1 << 13))

    assert len(left) == len(set(int(k) for k in np.concatenate(
        [check.keys[check.keys != 0], second.keys[second.keys != 0]])))
    for source in np.flatnonzero(second.keys):
        key = int(second.keys[source])
        merged = left.slot(key)
        expected = second.totals[source].copy()
        expected_counts = second.counts[source].copy()
        origin = check.slot(key)
        if origin >= 0:
            expected += check.totals[origin]
            expected_counts += check.counts[origin]
        assert left.totals[merged] == pytest.approx(expected)
        assert left.counts[merged] == pytest.approx(expected_counts)


def test_merging_survives_growth():
    """A merge that overflows the destination must grow and resume, not lose or double rows."""
    rng = np.random.default_rng(32)
    big = fast.FlatTable(1 << 6)
    parts = []
    for _ in range(4):
        part = fast.FlatTable(1 << 10)
        for key in rng.choice(50_000, size=200, replace=False):
            slot = part.slot(int(key) + 1, insert=True)
            part.totals[slot, 0] = 1.0
            part.counts[slot, 0] = 1.0
        parts.append(part)
    for part in parts:
        big.merge(part)

    expected = {}
    for part in parts:
        for source in np.flatnonzero(part.keys):
            expected[int(part.keys[source])] = expected.get(int(part.keys[source]), 0.0) + 1.0
    assert len(big) == len(expected)
    for key, total in expected.items():
        assert big.totals[big.slot(key), 0] == pytest.approx(total)


# --------------------------------------------------------------------------------------
# the four-column compaction
# --------------------------------------------------------------------------------------

def test_the_column_mapping_matches_the_key_it_is_derived_from():
    """
    `_column_of` replaces thirteen columns with four, and it is allowed to because the acting
    player's ranks are in the key. That claim is the whole basis of the layout, so it is checked
    against the obvious Python reading of the same key — including hands with repeated ranks,
    where distinct ranks and cards held come apart.
    """
    rng = np.random.default_rng(41)
    seen_duplicates = 0
    for _ in range(4000):
        held = tuple(sorted(rng.integers(0, cards.NUM_RANKS, size=int(rng.integers(1, 5)))))
        key = policy_module.InfoKey(
            seat=int(rng.integers(0, 2)), count=int(rng.integers(0, 32)),
            own_ranks=held, pile_tail=(), opp_cards_left=int(rng.integers(0, 5)),
            opp_said_go=False, flush_bucket=0)
        packed = policy_module.encode_key(key) + 1
        distinct = sorted(set(held))
        if len(distinct) < len(held):
            seen_duplicates += 1
        assert len(distinct) <= fast.NUM_ACTIONS
        for rank in range(cards.NUM_RANKS):
            expected = distinct.index(rank) if rank in distinct else -1
            assert fast._column_of(packed, rank) == expected, (held, rank)
    assert seen_duplicates > 200, 'the sample never exercised repeated ranks'


def test_the_compaction_round_trips_through_a_policy():
    """`to_policy` and `from_policy` are inverses, so nothing is lost by storing four columns."""
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])
    table = fast.train_table(sampler, 40_000, rng=np.random.default_rng(2))

    rebuilt = fast.FlatTable.from_policy(table.to_policy(), capacity=table.capacity)
    assert len(rebuilt) == len(table)
    for slot in np.flatnonzero(table.keys):
        key = int(table.keys[slot])
        mirror = rebuilt.slot(key)
        assert mirror >= 0
        assert rebuilt.totals[mirror] == pytest.approx(table.totals[slot])
        assert np.array_equal(rebuilt.counts[mirror], table.counts[slot])


def test_compaction_refuses_to_silently_drop_data():
    """
    A rank outside `own_ranks` has nowhere to go in four columns.

    It cannot arise from training — actions are drawn from the legal plays — but the failure
    mode of compaction is losing data quietly, so `from_policy` raises instead of truncating.
    """
    policy = policy_module.TabularPolicy()
    key = policy_module.InfoKey(seat=0, count=4, own_ranks=(2, 3), pile_tail=(),
                                opp_cards_left=3, opp_said_go=False, flush_bucket=0)
    policy.totals[key] = np.zeros(cards.NUM_RANKS)
    policy.counts[key] = np.zeros(cards.NUM_RANKS)
    policy.totals[key][11] = 4.0                     # a rank the key says is not held
    policy.counts[key][11] = 1.0
    with pytest.raises(ValueError, match='not in own_ranks'):
        fast.FlatTable.from_policy(policy)


def test_float32_totals_stay_accurate_over_a_long_run():
    """
    float32 carries the summed returns, so the rounding has to be shown to be irrelevant.

    Summed returns reach a few tens of thousands and increments are single-digit points, so the
    concern is accumulated rounding rather than range. Compared against a float64 sum of the
    same values, the resulting Q — which is what anything reads — must agree far inside the
    noise of the estimate itself.
    """
    rng = np.random.default_rng(43)
    values = rng.normal(0.0, 2.3, size=300_000)      # RETURN_SIGMA, measured in §12.3
    exact = np.float64(0.0)
    rough = np.float32(0.0)
    for value in values:
        exact += value
        rough = np.float32(rough + value)
    count = len(values)
    assert abs(float(rough) / count - exact / count) < 1e-4


def test_flat_policy_serves_the_same_values_as_the_dict():
    """
    `FlatPolicy` is what makes δ₂ measurable on a table too large to expand into a dict, so it
    has to agree with the dict everywhere — on visited keys, where the blend runs, and on
    unvisited ones, where the answer is the bare prior.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])
    table = fast.train_table(sampler, 60_000, rng=np.random.default_rng(5))
    dict_policy = table.to_policy()
    flat = fast.FlatPolicy(table)

    rng = np.random.default_rng(6)
    dealer, pone = random_hands(rng, 400)
    checked = visited = unvisited = 0
    for game in range(len(dealer)):
        hand = pegging.PeggingHand(dealer_ranks=list(dealer[game]),
                                   non_dealer_ranks=list(pone[game]))
        while not hand.is_done:
            legal = hand.legal_plays()
            if len(legal) > 1:
                key = policy_module.info_key(hand, 0)
                assert flat.action_values(key, hand, legal) == pytest.approx(
                    dict_policy.action_values(key, hand, legal), rel=1e-6, abs=1e-6)
                assert flat.distribution(key, hand, legal) == pytest.approx(
                    dict_policy.distribution(key, hand, legal), rel=1e-6, abs=1e-6)
                assert flat.best(key, hand, legal) == dict_policy.best(key, hand, legal)
                checked += 1
                if key in dict_policy.totals:
                    visited += 1
                else:
                    unvisited += 1
            hand.play(legal[int(rng.integers(len(legal)))] if len(legal) > 1 else legal[0])
    assert checked > 500
    assert visited > 50 and unvisited > 50, \
        f'need both paths exercised: {visited} visited, {unvisited} unvisited'


def test_a_layered_read_equals_reading_the_merged_table():
    """
    The invariant every round-based run rests on.

    A worker reads `base + its own new experience` and writes only the second. That is only
    sound if two tables read together give exactly what one table holding both would — which is
    true because a sum and a count add, but which is also precisely the kind of claim that is
    easy to state and easy to get subtly wrong. So it is checked at the level that matters:
    the same deals must produce the same plays, keys and points either way.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])
    left = fast.train_table(sampler, 30_000, rng=np.random.default_rng(11))
    right = fast.train_table(sampler, 30_000, rng=np.random.default_rng(12))

    pooled = fast.FlatTable(1 << 19)
    pooled.merge(left)
    pooled.merge(right)
    assert len(pooled) > len(left), 'the two halves must overlap only partly'

    rng = np.random.default_rng(13)
    count = 500
    dealer, pone = random_hands(rng, count)
    draws = rng.random(count * fast.MAX_DECISIONS)
    flush = np.zeros((count, 2), dtype=np.int64)
    policy = policy_module.TabularPolicy()

    def run(base_arrays, table):
        buffers = fast.Buffers(count)
        fast.play_batch(*base_arrays, table.keys, table.totals, table.counts, table.mask,
                        dealer, pone, flush, draws,
                        policy.prior_strength, grid_of(policy.temperature),
                        buffers.points, buffers.keys, buffers.actions, buffers.seats,
                        buffers.returns, buffers.lengths, table.used, table.limit, False)
        return buffers

    layered = run((left.keys, left.totals, left.counts, left.mask), right)
    single = run(fast.no_base(), pooled)

    assert np.array_equal(layered.lengths, single.lengths)
    assert np.array_equal(layered.points, single.points)
    assert np.array_equal(layered.actions, single.actions)
    assert np.array_equal(layered.keys, single.keys)
    assert layered.returns == pytest.approx(single.returns)


def test_rounds_and_workers_agree_on_the_pooled_result():
    """
    A round-based run and a single-round run must both be *valid* pools of their episodes.

    They cannot be compared move for move — different workers draw different deals — so what is
    checked is that both find comparable numbers of information sets and that the rounds path
    actually threads the base through, which shows up as a worker seeing keys it did not
    generate itself.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()

    one = fast.train_table_parallel(solution, 40_000, workers=2, rounds=1, seed=3)
    many = fast.train_table_parallel(solution, 40_000, workers=2, rounds=4, seed=3)
    assert len(one) > 5_000 and len(many) > 5_000
    assert abs(len(one) - len(many)) / len(one) < 0.15
    for table in (one, many):
        live = np.flatnonzero(table.keys)
        assert table.counts[live].sum() > 0
        assert len(table) == len(live)


def test_continuing_a_run_keeps_what_it_already_learned():
    """
    Training on top of an existing table must share it with the workers from the first round.

    Keying that on the round number rather than on the table having content would make a
    continued run start from nothing and then merge into it — which still produces a valid
    pooled table, just one that quietly wasted the warm start it was given.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()

    warm = fast.train_table_parallel(solution, 30_000, workers=2, rounds=1, seed=3)
    before = {int(k) for k in warm.keys[warm.keys != 0]}
    visits_before = float(warm.counts[np.flatnonzero(warm.keys)].sum())

    fast.train_table_parallel(solution, 30_000, workers=2, rounds=1, seed=99, table=warm)
    after = {int(k) for k in warm.keys[warm.keys != 0]}
    assert before <= after, 'continuing a run dropped keys it had already learned'
    assert float(warm.counts[np.flatnonzero(warm.keys)].sum()) > visits_before


@pytest.mark.parametrize('episodes,keys', [
    (500_000, 463_000), (4_000_000, 1_339_518), (32_000_000, 2_894_582),
    (67_108_864, 3_610_235), (268_435_456, 4_769_660), (1_073_741_824, 5_763_966),
])
def test_capacity_estimates_track_the_measured_key_counts(episodes, keys):
    """
    The sizing rule against the runs it was fitted to.

    It must leave room — a table that grows mid-run is only slow, one that is four times too
    large is gigabytes wasted — so the bound is two-sided: enough that the keys fit under the
    load limit without growing more than once, and not more than about six times the keys.
    """
    capacity = fast.estimate_capacity(episodes)
    assert capacity >= keys, f'{capacity:,} cannot even hold {keys:,} keys'
    assert capacity <= keys * 6, f'{capacity:,} slots for {keys:,} keys is wasteful'


class _HandStub:
    """Enough of a `PeggingHand` for the heuristic prior: the count and the visible pile."""

    def __init__(self, key):
        self.count = key.count
        self.pile = list(key.pile_tail)


def br_legal(key):
    from version_3.src.stage2_pegging import best_response as br

    return br.legal_plays(key.own_ranks, key.count)


def test_a_per_card_temperature_is_looked_up_from_the_key():
    """
    §6.9 measured the seats wanting different sharpness (dealer ~5, non-dealer ~15), which is
    already evidence that one global scalar is the wrong shape. A `(2, 4)` table indexed by seat
    and own-card is the smallest generalization, and the card index comes free from the key.
    """
    grid = np.zeros((2, 4))
    grid[DEALER] = [1.0, 2.0, 3.0, 4.0]
    grid[NON_DEALER] = [10.0, 20.0, 30.0, 40.0]
    policy = fast.FlatPolicy(fast.FlatTable(1 << 8), temperature=grid)

    for seat in (DEALER, NON_DEALER):
        for held in range(1, 5):
            key = policy_module.InfoKey(
                seat=seat, count=0, own_ranks=tuple(range(held)), pile_tail=(),
                opp_cards_left=4, opp_said_go=False, flush_bucket=0)
            assert policy.temperature_for(key) == pytest.approx(grid[seat][4 - held])

    # a scalar still behaves as one
    flat = fast.FlatPolicy(fast.FlatTable(1 << 8), temperature=7.0)
    key = policy_module.InfoKey(seat=DEALER, count=0, own_ranks=(1, 2), pile_tail=(),
                                opp_cards_left=4, opp_said_go=False, flush_bucket=0)
    assert flat.temperature_for(key) == pytest.approx(7.0)


def test_per_card_temperature_changes_only_the_targeted_cards():
    """A grid that differs from a scalar in one cell must move that cell's play and no other."""
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])
    table = fast.train_table(sampler, 40_000, rng=np.random.default_rng(4))

    grid = np.full((2, 4), 7.0)
    grid[DEALER][1] = 0.3                       # only the dealer's second card
    flat = fast.FlatPolicy(table, temperature=7.0)
    tuned = fast.FlatPolicy(table, temperature=grid)

    moved = same = 0
    for slot in np.flatnonzero(table.keys)[:4000]:
        key = policy_module.decode_key(int(table.keys[slot]) - 1)
        legal = list(br_legal(key))
        if len(legal) < 2:
            continue
        hand = _HandStub(key)
        left = flat.distribution(key, hand, legal)
        right = tuned.distribution(key, hand, legal)
        targeted = key.seat == DEALER and 4 - len(key.own_ranks) == 1
        if targeted:
            moved += int(not np.allclose(left, right))
        else:
            same += int(np.allclose(left, right))
            assert np.allclose(left, right), f'untargeted key changed: {key}'
    assert moved > 0, 'the targeted cell never actually differed'
    assert same > 0


def test_the_mixed_census_agrees_with_serving_the_policy():
    """
    The census is a compiled re-derivation of what `FlatPolicy.distribution` computes, so it has
    to agree with it. Checked per key rather than on the totals, because a census that was wrong
    by a constant would still produce a plausible-looking curve over thresholds.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])
    table = fast.train_table(sampler, 30_000, rng=np.random.default_rng(8))

    grid = np.full((2, 4), 7.0)
    grid[DEALER][1] = 3.0
    policy = fast.FlatPolicy(table, temperature=grid)

    served = []
    for slot in np.flatnonzero(table.keys):
        key = policy_module.decode_key(int(table.keys[slot]) - 1)
        legal = br_legal(key)
        if len(legal) < 2:
            continue
        served.append(float(policy.distribution(key, _HandStub(key), legal).max()))
    served = np.sort(np.array(served))

    report = fast.mixed_census(table, grid, [1e-1, 5e-2, 1e-2, 1e-3, 1e-4])
    assert report['decisions'] == len(served)
    assert report['sampled'] == len(served), 'this table fits under the sample cap'

    # the sample cap must bound `tops` without touching the counts or the denominator
    capped = fast.mixed_census(table, grid, [1e-1, 5e-2, 1e-2, 1e-3, 1e-4], sample=100)
    assert capped['decisions'] == report['decisions'], 'the cap changed the denominator'
    assert capped['sampled'] == 100
    assert list(capped['counts']) == list(report['counts']), 'the cap changed the counts'
    assert np.sort(report['tops']) == pytest.approx(served, abs=1e-9)

    # the counts are the tail of that same distribution
    for index, alpha in enumerate([1e-1, 5e-2, 1e-2, 1e-3, 1e-4]):
        assert report['counts'][index] == int((served < 1.0 - alpha).sum()), alpha
    # Nested the other way than one first expects: the alphas descend, so the threshold
    # `1 - alpha` *rises* and each stricter test counts more nodes, not fewer.
    assert list(report['counts']) == sorted(report['counts'])
    assert report['counts'][0] < report['counts'][-1]


def test_the_census_skips_forced_plays():
    """One legal card is not a decision and must not appear in the denominator."""
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])
    table = fast.train_table(sampler, 20_000, rng=np.random.default_rng(9))

    report = fast.mixed_census(table, 7.0, [1e-2])
    decisions = sum(1 for slot in np.flatnonzero(table.keys)
                    if len(br_legal(policy_module.decode_key(int(table.keys[slot]) - 1))) >= 2)
    assert report['decisions'] == decisions
    assert report['decisions'] <= len(table)


def test_training_honours_a_per_card_temperature_grid():
    """
    The trainer has to be able to match the serving grid, because §6.9.2 measured train/serve
    mismatch as costing more than thirty-two times the episodes. A grid that differs from a flat
    one must therefore produce a different table, and a grid that is flat must reproduce the
    scalar path exactly.
    """
    from version_3.src.stage1_discard import solver as solver_module

    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])

    scalar = fast.train_table(sampler, 20_000, rng=np.random.default_rng(3), temperature=7.0)
    flat = fast.train_table(sampler, 20_000, rng=np.random.default_rng(3),
                            temperature=np.full((2, 4), 7.0))
    assert len(flat) == len(scalar)
    for slot in np.flatnonzero(scalar.keys):
        mirror = flat.slot(int(scalar.keys[slot]))
        assert mirror >= 0
        assert flat.totals[mirror] == pytest.approx(scalar.totals[slot])
        assert np.array_equal(flat.counts[mirror], scalar.counts[slot])

    grid = np.full((2, 4), 7.0)
    grid[DEALER][0] = 0.5                       # only the dealer's first card
    shaped = fast.train_table(sampler, 20_000, rng=np.random.default_rng(3), temperature=grid)
    differences = 0
    for slot in np.flatnonzero(scalar.keys):
        mirror = shaped.slot(int(scalar.keys[slot]))
        if mirror < 0 or not np.allclose(shaped.counts[mirror], scalar.counts[slot]):
            differences += 1
    assert differences > 0, 'a per-card grid produced an identical table; it is not wired'

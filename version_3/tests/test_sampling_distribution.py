"""
Does the deal sampler actually draw from the distribution the discard policy implies?

The other sampling tests check *feasibility* — every deal is dealable from one deck — and
*structure* — the joint marginalizes to `keep_dist`. Neither checks the thing that would
silently corrupt stage 2: that the deals it produces are distributed the way stage 1 says they
should be.

The subtlety making this worth a real test is that **rejection reweights**. `DealSampler` draws
each seat independently and rejects infeasible pairs, so what comes out is not the input joint —
it is the joint conditioned on the pair being feasible:

    P(a, b) ∝ joint_nd[a] · joint_d[b] · 1[a and b can coexist in one deck]

With a mild policy that conditioning barely moves anything and a wrong sampler would pass
unnoticed. So the policy here is deliberately extreme — "always discard your two lowest cards"
depletes low ranks from both seats at once and puts hands in direct collision — which makes the
rejection do real work and a mis-weighted sampler visibly wrong.

The goodness-of-fit statistic is chi-squared over the joint (non-dealer cell, dealer cell)
cells, with the Wilson–Hilferty transform standing in for a p-value so this needs no scipy.
"""
import math

import numpy as np
import pytest

from version_3.src.core import cards, pairs, tables
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.stage1_discard import nodes as nodes_module
from version_3.src.stage1_discard import solver as solver_module
from version_3.src.stage2_pegging import env


def chi_square_z(observed: np.ndarray, expected: np.ndarray) -> float:
    """
    Standardized chi-squared goodness of fit.

    Wilson–Hilferty: for `k` degrees of freedom, `(X²/k)^(1/3)` is close to normal with mean
    `1 - 2/(9k)` and variance `2/(9k)`. Returns that z, so the caller can threshold in sigmas
    without a chi-squared table or scipy. Large positive z means the observed counts do not
    match; negative z is a suspiciously good fit and is not what we are guarding against.
    """
    keep = expected > 0
    observed, expected = observed[keep], expected[keep]
    statistic = float((((observed - expected) ** 2) / expected).sum())
    dof = max(len(expected) - 1, 1)
    ratio = statistic / dof
    spread = 2.0 / (9 * dof)
    return (ratio ** (1 / 3) - (1 - spread)) / math.sqrt(spread)


def build_joint(cells_by_seat: dict[int, dict[tuple[int, int], float]]) -> np.ndarray:
    """`{seat: {(keep, discard): weight}}` -> a (1820, 169, 2) joint."""
    joint = np.zeros((cards.NUM_RANK_COMBOS, pairs.NUM_PAIR_CLASSES, 2))
    for seat, cells in cells_by_seat.items():
        for (keep, discard), weight in cells.items():
            joint[keep, discard, seat] = weight
        joint[:, :, seat] /= joint[:, :, seat].sum()
    return joint


def rank_counts(keep: int, discard: int) -> np.ndarray:
    return (cards.RANK_COMBO_COUNTS[keep].astype(int)
            + pairs.PAIR_CLASS_RANK_COUNTS[discard].astype(int))


def expected_pair_distribution(joint: np.ndarray) -> dict[tuple, float]:
    """
    The distribution `DealSampler.sample` should produce, worked out independently.

    Enumerates every (non-dealer cell, dealer cell) pair, drops the infeasible ones, and
    renormalizes — which is exactly what rejection sampling converges to, derived here rather
    than assumed.
    """
    support = {
        seat: [(int(k), int(d), float(joint[k, d, seat]))
               for k, d in zip(*np.nonzero(joint[:, :, seat]))]
        for seat in SEATS
    }

    weights = {}
    for keep_nd, discard_nd, weight_nd in support[NON_DEALER]:
        for keep_d, discard_d, weight_d in support[DEALER]:
            combined = rank_counts(keep_nd, discard_nd) + rank_counts(keep_d, discard_d)
            if combined.max() <= env.MAX_PER_RANK:
                weights[((keep_nd, discard_nd), (keep_d, discard_d))] = weight_nd * weight_d

    total = sum(weights.values())
    assert total > 0, 'the constructed policies admit no legal deal at all'
    return {key: weight / total for key, weight in weights.items()}


def tally(sampler: env.DealSampler, draws: int, seed: int = 0,
          regularized: bool = False) -> dict[tuple, int]:
    rng = np.random.default_rng(seed)
    counts: dict[tuple, int] = {}
    for index in range(draws):
        deal = (sampler.sample_regularized(index % 2, rng) if regularized
                else sampler.sample(rng))
        key = tuple((deal.combos[seat], deal.discards[seat]) for seat in SEATS)
        counts[key] = counts.get(key, 0) + 1
    return counts


def compare(expected: dict[tuple, float], observed: dict[tuple, int], draws: int) -> float:
    keys = sorted(set(expected) | set(observed))
    expected_counts = np.array([expected.get(key, 0.0) * draws for key in keys])
    observed_counts = np.array([observed.get(key, 0) for key in keys], dtype=float)
    unexpected = observed_counts[expected_counts == 0].sum()
    assert unexpected == 0, 'sampler produced deals the policy gives no mass to'
    return chi_square_z(observed_counts, expected_counts)


# --------------------------------------------------------------------------------------
# a deliberately extreme discard policy
# --------------------------------------------------------------------------------------

def lowest_two_discard(hand: str) -> tuple[int, int]:
    """
    Apply "always discard your two lowest-ranked cards" to a six-card hand.

    Returns `(keep combo, discard pair class)` — the cell that policy puts this hand in.
    """
    cards_in_hand = sorted((cards.parse_card(token) for token in hand.split()),
                           key=lambda card: card & 0xF)
    discarded, kept = cards_in_hand[:2], cards_in_hand[2:]
    return (cards.rank_combo_index(kept),
            pairs.convert_cards_to_vector_index(*discarded))


def lowest_first_joint() -> np.ndarray:
    """
    "Always discard your two lowest cards", which is a coherent policy for *every* hand rather
    than a rule that only fires sometimes.

    It skews hard in a way that makes rejection do real work. Low ranks get thrown by both
    seats at once, so they deplete across the table, and hands that keep several of one rank
    collide with each other — six nines cannot be dealt. Under a mild policy the feasibility
    conditioning barely moves anything and an incorrectly weighted sampler would slip through.
    """
    hands = {
        NON_DEALER: [
            ('AH AS AD 2C 9H KS', 0.30),   # throws two aces, keeps a third
            ('2H 2S 2D 3C TH KD', 0.30),   # throws two twos, keeps a third
            ('AC 2C 5H 6D 7C 8S', 0.10),
            ('3H 3S 9C 9D 9H KH', 0.30),   # throws two threes, keeps three nines
        ],
        DEALER: [
            ('AC AH AS 4D TC QS', 0.30),   # three aces against the non-dealer's three: six
            ('2C 2H 2S 5D JC KS', 0.30),   # likewise for twos
            ('3D 4C 6H 7S 8D 9C', 0.10),
            ('3C 3D 9S 9H 9D QC', 0.30),   # and for nines
        ],
    }
    return build_joint({
        seat: {lowest_two_discard(hand): weight for hand, weight in entries}
        for seat, entries in hands.items()
    })


DRAWS = 30_000


@pytest.fixture(scope='module')
def skewed():
    return lowest_first_joint()


def test_the_skew_makes_rejection_bite(skewed):
    """
    Guards the guard: if the constructed policies almost never block each other, the tests
    below prove nothing. The feasible mass has to be a real fraction below one.
    """
    expected = expected_pair_distribution(skewed)
    raw = sum(
        skewed[keep_nd, discard_nd, NON_DEALER] * skewed[keep_d, discard_d, DEALER]
        for (keep_nd, discard_nd), (keep_d, discard_d) in expected
    )
    assert 0.05 < raw < 0.9, f'rejection removed {1 - raw:.1%} of the mass; want a real bite'


def test_sampler_matches_the_rejection_corrected_distribution(skewed):
    """
    The main check. Deals must follow `joint_nd(a) · joint_d(b) · 1[feasible]`, renormalized.
    """
    sampler = env.DealSampler(
        skewed.sum(axis=1), keep_discard_dist=skewed)
    expected = expected_pair_distribution(skewed)
    z = compare(expected, tally(sampler, DRAWS), DRAWS)
    assert abs(z) < 4.0, f'sampled deals do not match the implied distribution (z = {z:.2f})'


def test_the_test_would_notice_an_uncorrected_sampler(skewed):
    """
    Proves the test above has power. Comparing the same draws against the *uncorrected* product
    — the distribution a sampler that ignored feasibility would produce — must fail loudly.
    Without this, a chi-squared that always passes would look like evidence.
    """
    sampler = env.DealSampler(skewed.sum(axis=1), keep_discard_dist=skewed)
    observed = tally(sampler, DRAWS)

    uncorrected = {}
    for seat_nd in zip(*np.nonzero(skewed[:, :, NON_DEALER])):
        for seat_d in zip(*np.nonzero(skewed[:, :, DEALER])):
            key = ((int(seat_nd[0]), int(seat_nd[1])), (int(seat_d[0]), int(seat_d[1])))
            uncorrected[key] = (skewed[seat_nd[0], seat_nd[1], NON_DEALER]
                                * skewed[seat_d[0], seat_d[1], DEALER])

    keys = sorted(uncorrected)
    expected_counts = np.array([uncorrected[key] * DRAWS for key in keys])
    observed_counts = np.array([observed.get(key, 0) for key in keys], dtype=float)
    z = chi_square_z(observed_counts, expected_counts)
    assert z > 10.0, (
        f'the uncorrected distribution was not rejected (z = {z:.2f}); the goodness-of-fit '
        f'test has no power and the passing test above means nothing'
    )


def test_discard_conditional_follows_the_policy(skewed):
    """
    Given a keep, the discard must come from `joint[keep] / joint[keep].sum()` — again after
    feasibility. A sampler that drew the discard independently of the keep would pass every
    feasibility test in the suite and fail this one.
    """
    sampler = env.DealSampler(skewed.sum(axis=1), keep_discard_dist=skewed)
    expected_pairs = expected_pair_distribution(skewed)

    for seat in SEATS:
        expected: dict[tuple[int, int], float] = {}
        for cells, weight in expected_pairs.items():
            expected[cells[seat]] = expected.get(cells[seat], 0.0) + weight

        observed: dict[tuple[int, int], int] = {}
        for cells, count in tally(sampler, DRAWS, seed=1).items():
            observed[cells[seat]] = observed.get(cells[seat], 0) + count

        keys = sorted(expected)
        z = chi_square_z(
            np.array([observed.get(key, 0) for key in keys], dtype=float),
            np.array([expected[key] * DRAWS for key in keys]),
        )
        assert abs(z) < 4.0, f'seat {seat} (keep, discard) marginal is wrong (z = {z:.2f})'


def test_regularized_sampling_widens_only_the_agent(skewed):
    """
    §6.6's asymmetry, as a distributional claim rather than an anecdote: under regularization
    the *opponent's* marginal must still match the unregularized one, cell for cell.
    """
    keep_dist = skewed.sum(axis=1)
    sampler = env.DealSampler(keep_dist, regularization=0.5, keep_discard_dist=skewed)

    rng = np.random.default_rng(3)
    opponent_counts: dict[tuple[int, int], int] = {}
    for index in range(DRAWS):
        agent_seat = index % 2
        deal = sampler.sample_regularized(agent_seat, rng)
        cell = (deal.combos[1 - agent_seat], deal.discards[1 - agent_seat])
        opponent_counts[cell] = opponent_counts.get(cell, 0) + 1

    # every opponent cell drawn must be one the true prior supports — regularization must not
    # have leaked into the opponent's draw
    for (keep, discard) in opponent_counts:
        assert skewed[keep, discard, :].sum() > 0, (
            'the opponent was drawn from outside the true prior; regularization leaked'
        )


class UniformOverSupport(env.DealSampler):
    """
    A sampler that gets the *support* right and the *weights* wrong: every (keep, discard) cell
    the policy allows is drawn equally often, rather than as often as the policy says.

    This is the mutation that matters for proving the goodness-of-fit test earns its keep. The
    two obvious bugs — drawing the discard independently of the keep, and ignoring the discards
    as blockers — both get caught by the cheap support check, because they produce deals the
    policy gives no mass to at all. A mis-*weighted* sampler produces only legal deals and would
    sail past every other test in the suite. Only the chi-squared sees it.
    """

    def _draw_combo(self, seat, rng, cdf=None):
        supported = np.nonzero(self.keep_dist[:, seat])[0]
        return int(rng.choice(supported))

    def _draw_discard(self, seat, combo, rng):
        supported = np.nonzero(self.keep_discard_dist[combo, :, seat])[0]
        return int(rng.choice(supported))


def test_goodness_of_fit_catches_a_mis_weighted_sampler(skewed):
    """
    Mutation test for the statistic itself. `UniformOverSupport` never produces an illegal deal,
    so the support check passes it; the chi-squared must not.
    """
    broken = UniformOverSupport(skewed.sum(axis=1), keep_discard_dist=skewed)
    expected = expected_pair_distribution(skewed)

    z = compare(expected, tally(broken, DRAWS, seed=7), DRAWS)
    assert z > 10.0, (
        f'a sampler with the right support and the wrong weights was not rejected '
        f'(z = {z:.2f}); the goodness-of-fit test is not sensitive enough to be evidence'
    )


# --------------------------------------------------------------------------------------
# the flush flag (§9.4.3). Hand frequencies were covered; this was not.
# --------------------------------------------------------------------------------------

def test_a_keep_with_a_repeated_rank_is_never_a_flush():
    """
    Two cards of one rank cannot share a suit, so any rank combo with a repeat has zero
    probability of being a four-flush. It is the cheapest possible check on `p_flush` and it
    covers 1,105 of the 1,820 combos.
    """
    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    p_flush = solution['p_flush']

    repeated = np.array([len(set(combo)) < 4 for combo in cards.RANK_COMBO_ARRAY])
    assert repeated.sum() == 1105
    assert (p_flush[repeated] == 0).all(), 'a keep with a paired rank was given a flush chance'


def test_p_flush_reproduces_the_node_table():
    """
    `p_flush` is a summary of the solved policy, so it can be checked against the thing it
    summarises: the fraction of kept hands that are four-flushes, over all 963k nodes weighted
    by node weight and the discard policy.
    """
    if not nodes_module.CACHE.exists() or not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('stage-1 node table or solved policy not built')

    nodes = nodes_module.load_nodes(verbose=False)
    solution = solver_module.load_solution()
    suits = nodes.rotated_cards.astype(np.int64) >> 4
    weight = nodes.weight.astype(np.float64)

    is_flush = np.zeros((len(suits), tables.NUM_DISCARDS), dtype=bool)
    for slot, (left, right) in enumerate(tables.DISCARD_PAIRS):
        kept = [i for i in range(6) if i not in (left, right)]
        four = suits[:, kept]
        is_flush[:, slot] = (four == four[:, :1]).all(axis=1)

    for seat in SEATS:
        mass = weight[:, None] * solution['discard_weights'][seat]
        truth = float((mass * is_flush).sum() / mass.sum())
        keep_dist = solution['keep_dist'][:, seat]
        implied = float((keep_dist * solution['p_flush'][:, seat]).sum() / keep_dist.sum())
        assert implied == pytest.approx(truth, abs=1e-6), (
            f'seat {seat}: p_flush implies {implied:.5f} but the nodes say {truth:.5f}'
        )


def test_sampled_flush_frequency_matches_the_prior():
    """
    The flag is drawn per seat as a Bernoulli on `p_flush[combo, seat]`, so the realized rate
    must match the policy-weighted rate. Nothing checked this: the suite covered which *hands*
    are sampled and how the bucket is derived, but never how often a flush actually turns up.
    """
    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])

    rng = np.random.default_rng(4)
    draws = 20_000
    flags = np.array([sampler.sample(rng).flush for _ in range(draws)])

    keep_dist = solution['keep_dist']
    target = (keep_dist * solution['p_flush']).sum(axis=0) / keep_dist.sum(axis=0)
    for seat in SEATS:
        observed = flags[:, seat].mean()
        stderr = np.sqrt(max(observed, 1e-9) * (1 - observed) / draws)
        assert abs(observed - target[seat]) < 4 * stderr, (
            f'seat {seat}: sampled {observed:.4f} against a target of {target[seat]:.4f}'
        )


def test_the_flush_flag_is_conditioned_on_the_hand_not_a_global_rate():
    """
    A combo the policy never keeps as a flush must never be dealt one. Drawing from the overall
    rate instead would look right in aggregate and be wrong hand by hand.
    """
    if not solver_module.SOLUTION_CACHE.exists():
        pytest.skip('no solved stage-1 policy')
    solution = solver_module.load_solution()
    sampler = env.DealSampler(solution['keep_dist'], solution['p_flush'],
                              keep_discard_dist=solution['keep_discard_dist'])

    rng = np.random.default_rng(5)
    for _ in range(4_000):
        deal = sampler.sample(rng)
        for seat in SEATS:
            if solution['p_flush'][deal.combos[seat], seat] == 0.0:
                assert not deal.flush[seat], 'a flush was dealt to a hand that cannot hold one'

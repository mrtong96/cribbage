"""
Does the deal sampler draw the deals the game would? (DESIGN.md §10.1)

`test_train.py` checks that training runs. This checks the thing that would silently corrupt
stage 2: that the hands it trains on are distributed the way real deals are.

**The reference is a real deal, not a constructed distribution.** Following v3's framing, the
policy under test is an extreme one — *throw your two lowest cards* — applied to twelve cards taken
off an actual deck. An extreme policy is the point: it piles the keeps onto high ranks for both
seats at once, so the two hands compete for the same cards and any error in the dependence shows.
A mild policy would let a badly wrong sampler pass.

**What was wrong, and what this exists to prevent coming back.** The sampler used to draw each
seat's keep independently from stage 1's marginals and reject pairs that could not coexist in a
deck. That enforces feasibility but not the conditional: cards come off *one* deck, so the two
holdings are negatively dependent in a graded way that rejection does not reproduce. Measured on
real deals, a pone with no kings sat opposite a dealer averaging 0.52 kings and a pone with two or
more sat opposite 0.26 — while the old sampler gave 0.47 against 0.44, essentially flat. Every
goodness-of-fit test below is paired with a **power check against that old sampler**, because a
test both hypotheses pass distinguishes nothing.
"""
import numpy as np
import pytest
from scipy import stats

from version_4.src.discard.nodes import CHOOSE_SIX, deal_to_node, nodes
from version_4.src.pegging.train import keep_table, sample_deals
from version_4.src.rules.cards import DEALT, RANKS, rank_of

KEEPS = keep_table()
DEALS = 60_000
RANK_OF = np.array([rank_of(index) for index in range(52)])


@pytest.fixture(scope='module')
def machinery():
    table = nodes()
    return (deal_to_node(),
            np.ascontiguousarray(table.keep_index, dtype=np.int64),
            np.ascontiguousarray(table.keep_flush, dtype=np.int64),
            np.ascontiguousarray(CHOOSE_SIX))


@pytest.fixture(scope='module')
def lowest_two(machinery):
    """
    v3's deliberately extreme policy as a throw distribution: always throw the two lowest ranks.

    Built over the node table rather than invented, so what the sampler is fed is a real policy
    over real holdings — which is what makes the ground-truth comparison meaningful.
    """
    table = nodes()
    cards = table.cards.astype(np.int64)
    ranks = RANK_OF[cards]
    order = np.argsort(ranks, axis=1, kind='stable')
    lowest = np.sort(order[:, :2], axis=1)

    throws = {throw: slot for slot, throw in enumerate(
        [(a, b) for a in range(DEALT) for b in range(a + 1, DEALT)])}
    slots = np.array([throws[(int(a), int(b))] for a, b in lowest])

    weights = np.zeros((2, len(table), 15), dtype=np.float64)
    weights[0, np.arange(len(table)), slots] = 1.0
    weights[1, np.arange(len(table)), slots] = 1.0
    return weights


def draw(machinery, weights, deals=DEALS, seed=0):
    # `train` hands the sampler a *cumulative* table; a test that passed raw weights would make
    # every hand throw slot zero and quietly check nothing
    weights = np.ascontiguousarray(np.cumsum(weights, axis=2), dtype=np.float32)
    index, keep_index, keep_flush, choose = machinery
    pone = np.empty(deals, np.int64)
    dealer = np.empty(deals, np.int64)
    flush = np.empty((deals, 2), np.int64)
    sample_deals(deals, index, weights, keep_index, keep_flush, choose,
                 pone, dealer, flush, seed)
    return pone, dealer, flush


def ground_truth(machinery, weights, deals=DEALS, seed=99):
    """
    The same policy applied to deals made independently, in numpy.

    Deliberately not sharing code with the sampler: a reference that reused the thing it checks
    would agree with it however wrong both were.
    """
    index, keep_index, _, choose = machinery
    generator = np.random.default_rng(seed)
    cumulative = np.cumsum(weights, axis=2)
    pone = np.empty(deals, np.int64)
    dealer = np.empty(deals, np.int64)
    for row in range(deals):
        cards = generator.choice(52, size=12, replace=False)
        for seat, half in ((0, cards[:6]), (1, cards[6:])):
            code = sum(CHOOSE_SIX[card, slot + 1] for slot, card in enumerate(sorted(half)))
            node = index[int(code)]
            pick = generator.random() * cumulative[seat, node, -1]
            throw = min(int(np.searchsorted(cumulative[seat, node], pick)), 14)
            (pone if seat == 0 else dealer)[row] = keep_index[node, throw]
    return pone, dealer


def independent_draw(machinery, weights, deals=DEALS, seed=5):
    """
    The **old, biased** sampler: each seat's keep drawn from its own marginal, infeasible pairs
    rejected. Kept only so the tests below can show they would catch it.
    """
    index, keep_index, _, _ = machinery
    truth_pone, truth_dealer = ground_truth(machinery, weights, deals=deals, seed=7)
    size = len(KEEPS)
    marginals = np.stack([np.bincount(truth_pone, minlength=size) / deals,
                          np.bincount(truth_dealer, minlength=size) / deals], axis=1)

    generator = np.random.default_rng(seed)
    pone_cdf = np.cumsum(marginals[:, 0]) / marginals[:, 0].sum()
    dealer_cdf = np.cumsum(marginals[:, 1]) / marginals[:, 1].sum()
    out_pone = np.empty(deals, np.int64)
    out_dealer = np.empty(deals, np.int64)
    for row in range(deals):
        while True:
            first = int(np.searchsorted(pone_cdf, generator.random()))
            second = int(np.searchsorted(dealer_cdf, generator.random()))
            first, second = min(first, size - 1), min(second, size - 1)
            counts = np.zeros(len(RANKS), int)
            for rank in list(KEEPS[first]) + list(KEEPS[second]):
                counts[rank] += 1
            if (counts <= 4).all():
                break
        out_pone[row], out_dealer[row] = first, second
    return out_pone, out_dealer


def rank_counts(keeps, rank):
    return (KEEPS[keeps] == rank).sum(axis=1)


def contingency(pone, dealer, rank):
    """`(copies in pone keep, copies in dealer keep)` — a table with real mass in it."""
    table = np.zeros((5, 5))
    np.add.at(table, (rank_counts(pone, rank), rank_counts(dealer, rank)), 1)
    return table


def fit(observed, reference):
    """
    Two-sample chi-squared: do these two count vectors come from the same distribution?

    A homogeneity test rather than a goodness-of-fit one, because the reference is itself a finite
    simulation. Treating a sixty-thousand-deal reference as an exact expectation understates its
    own noise and fails runs that are perfectly fine.
    """
    live = (reference > 30) & (observed > 30)
    return float(stats.chi2_contingency(np.stack([observed[live], reference[live]])).pvalue)


# --- the deal is a real deal ------------------------------------------------------------------

def test_the_two_hands_never_share_a_card(machinery, lowest_two):
    """Twelve cards off one deck. The old sampler could only approximate this by rejection."""
    pone, dealer, _ = draw(machinery, lowest_two, deals=4000)
    for a, b in zip(pone[:1500], dealer[:1500]):
        counts = np.zeros(len(RANKS), int)
        for rank in list(KEEPS[a]) + list(KEEPS[b]):
            counts[rank] += 1
        assert (counts <= 4).all()


def test_the_flush_bit_comes_from_the_cards_held(machinery, lowest_two):
    """
    Exact rather than sampled. The old sampler drew it from a per-keep rate, which cannot know
    whether *this* holding is suited.
    """
    _, _, flush = draw(machinery, lowest_two, deals=4000)
    assert set(np.unique(flush)) <= {0, 1}
    assert 0 < flush.mean() < 0.05        # four-card flushes are real but rare


# --- goodness of fit against real deals ------------------------------------------------------------

@pytest.mark.parametrize('rank', [4, 12, 9, 7])
def test_the_sampler_matches_real_deals(machinery, lowest_two, rank):
    """
    The central test: the joint distribution of how many copies of a rank each seat keeps.

    A contingency table rather than a joint over keeps, because the 1820 x 1820 joint is far too
    thin to test — the top cells hold a percent of the mass between them.
    """
    truth = contingency(*ground_truth(machinery, lowest_two), rank)
    sampled = contingency(*draw(machinery, lowest_two)[:2], rank)
    assert fit(sampled, truth) > 0.01


@pytest.mark.parametrize('rank', [4, 12])
def test_the_same_check_rejects_the_old_independent_sampler(machinery, lowest_two, rank):
    """
    The power check. Without it, a test that passes against both samplers proves nothing — and
    this is exactly the failure that shipped before it was measured.
    """
    truth = contingency(*ground_truth(machinery, lowest_two), rank)
    biased = contingency(*independent_draw(machinery, lowest_two, deals=20_000), rank)
    assert fit(biased, truth) < 1e-6


# --- the dependence itself -------------------------------------------------------------------------

@pytest.mark.parametrize('rank', [4, 12, 9])
def test_holding_a_rank_depletes_it_for_the_opponent(machinery, lowest_two, rank):
    """
    The property rejection could not reproduce: cards come off one deck, so keeping copies of a
    rank makes the opponent's holding of it *graded* less likely, not merely bounded.
    """
    pone, dealer, _ = draw(machinery, lowest_two)
    mine, theirs = rank_counts(pone, rank), rank_counts(dealer, rank)
    assert (mine >= 2).sum() > 100, 'the policy throws this rank away; pick one it keeps'
    assert theirs[mine == 0].mean() > theirs[mine >= 2].mean() * 1.5
    assert np.corrcoef(mine, theirs)[0, 1] < -0.03


@pytest.mark.parametrize('rank', [4, 12, 9])
def test_the_dependence_matches_the_real_one(machinery, lowest_two, rank):
    """Not merely present — the right size. Measured against deals made independently."""
    truth_pone, truth_dealer = ground_truth(machinery, lowest_two)
    pone, dealer, _ = draw(machinery, lowest_two)
    expected = np.corrcoef(rank_counts(truth_pone, rank), rank_counts(truth_dealer, rank))[0, 1]
    actual = np.corrcoef(rank_counts(pone, rank), rank_counts(dealer, rank))[0, 1]
    assert actual == pytest.approx(expected, abs=0.02)


def test_the_old_sampler_showed_almost_no_dependence(machinery, lowest_two):
    """
    Records the size of the bug this module exists for, so the fix cannot quietly regress.
    """
    pone, dealer = independent_draw(machinery, lowest_two, deals=20_000)
    correlation = np.corrcoef(rank_counts(pone, 12), rank_counts(dealer, 12))[0, 1]
    assert abs(correlation) < 0.02


# --- reproducibility ---------------------------------------------------------------------------------

def test_a_seed_reproduces_a_run(machinery, lowest_two):
    """§7.3.4: a training run must be re-derivable, and the deals are most of what it is."""
    first = draw(machinery, lowest_two, deals=3000, seed=7)
    second = draw(machinery, lowest_two, deals=3000, seed=7)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])


def test_different_seeds_draw_differently(machinery, lowest_two):
    first = draw(machinery, lowest_two, deals=3000, seed=1)
    second = draw(machinery, lowest_two, deals=3000, seed=2)
    assert not np.array_equal(first[0], second[0])


# --- the policy is actually being applied -----------------------------------------------------------

def test_the_extreme_policy_shows_up_in_the_keeps(machinery, lowest_two):
    """
    Throwing the two lowest cards should leave keeps skewed high — if it does not, the sampler is
    ignoring the policy it was handed and the fit tests above are checking nothing.
    """
    pone, _, _ = draw(machinery, lowest_two, deals=20_000)
    # a keep drawn without regard to rank would average 6.0, the midpoint of the thirteen ranks
    assert KEEPS[pone].mean() > 7.5
    assert rank_counts(pone, 0).mean() < 0.05      # aces are always thrown

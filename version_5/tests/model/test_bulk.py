"""
The discard solved as a matrix (DESIGN.md §5.4, §6.5, §6.8).

**Two implementations of §5.4 exist and that is the risk these tests are for.** `Discard` prices one
hand and `Bulk` prices a batch, and §6.5 is written about exactly this: two descriptions of one rule
do not have to disagree loudly to be wrong. So the load-bearing test is that they agree on every
candidate's value and on the throw chosen, over a sample, at both seats -- and the rest of the file
checks the places where `Bulk` reaches an answer by a *different route* than `Discard` does, since
those are the joins where a drift could start.

The agreement is to `float32` rather than bit-exact, because both carry the crib at that width and
reach it by different orders of operations (§6.9). What is pinned is that the gap stays inside the
arithmetic, at 1e-5 on values near twenty.
"""
from itertools import combinations
from math import comb

import numpy as np
import pytest

from version_5.src.jit import isomorphism as iso
from version_5.src.model import bulk, crib, shows
from version_5.src.model.discard import Discard, Pegging, Terms, additive
from version_5.src.model import head
from version_5.src.model.head import holdings_of
from version_5.src.rules.cards import deck_of
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import MINI, STANDARD

SMALL = MINI
TOLERANCE = 1e-5


@pytest.fixture(scope='module')
def parts():
    n = len(holdings_of(SMALL, 0))
    return (crib.crib_for(SMALL),
            Pegging(np.arange(n * n, dtype=np.float64).reshape(n, n) / (n * n),
                    np.ones((n, n)), SMALL),
            shows.table_for(SMALL))


@pytest.fixture(scope='module')
def pair(parts):
    """The two solvers over identical tables -- the only way the comparison means anything."""
    return bulk.Bulk(SMALL, *parts), Discard(SMALL, *parts)


def sample(size, count, seed=0):
    rng = np.random.default_rng(seed)
    deck = deck_of(size)
    return np.array([rng.permutation(deck)[:size.dealt] for _ in range(count)])


# --- the test the file exists for -----------------------------------------------------------------

@pytest.mark.parametrize('seat', [Seat.DEALER, Seat.PONE])
def test_the_batch_agrees_with_the_one_at_a_time_solver(pair, seat):
    """
    **Every candidate, both seats, against `Discard`.** Not just the chosen throw: a solver that
    agreed only on the argmax could be wrong everywhere else and would still pass a ladder, which is
    the shape of silent failure §6.5 exists to prevent.
    """
    fast, slow = pair
    hands = sample(SMALL, 60)
    got = fast.values(hands, seat)

    for i, six in enumerate(hands):
        want = {c.throw: c.value for c in slow.rank(tuple(int(x) for x in six), seat)}
        for t, throw in enumerate(six[fast._slots]):
            assert got[i, t] == pytest.approx(want[tuple(int(x) for x in throw)], abs=TOLERANCE)


@pytest.mark.parametrize('seat', [Seat.DEALER, Seat.PONE])
def test_the_batch_throws_the_same_cards(pair, seat):
    fast, slow = pair
    hands = sample(SMALL, 60, seed=1)
    chosen = fast.choose(hands, seat)
    for i, six in enumerate(hands):
        want = slow.choose(seat, tuple(int(x) for x in six))
        assert tuple(int(x) for x in chosen[i]) == want


def test_an_opponent_distribution_reaches_both_solvers_the_same_way(parts):
    """The correction §10.1 names has to survive the change of shape, not just the default path."""
    rng = np.random.default_rng(3)
    opponent = rng.dirichlet(np.ones(crib.classes(SMALL)))
    fast = bulk.Bulk(SMALL, *parts, opponent=opponent)
    slow = Discard(SMALL, *parts, opponent=opponent)

    hands = sample(SMALL, 30, seed=4)
    got = fast.values(hands, Seat.DEALER)
    for i, six in enumerate(hands):
        want = {c.throw: c.value for c in slow.rank(tuple(int(x) for x in six), Seat.DEALER)}
        for t, throw in enumerate(six[fast._slots]):
            assert got[i, t] == pytest.approx(want[tuple(int(x) for x in throw)], abs=TOLERANCE)


def test_the_batch_size_moves_only_the_last_bits(pair):
    """
    **Batching changes the answer in the last bits, and that is BLAS rather than a bug.** A `float32`
    GEMM picks its blocking and accumulation order from the shape of the matrices, so the same hand
    priced alone and priced among forty reaches the same number by different summations.

    Asserted as a bound rather than as equality, because equality is not available and pretending
    otherwise would mean choosing a batch size for reproducibility instead of for speed. Worth
    knowing when two sweeps are compared: run them at the same batch size or expect 1e-6.
    """
    fast, _ = pair
    hands = sample(SMALL, 40, seed=5)
    whole = fast.values(hands, Seat.DEALER)
    apart = np.concatenate([fast.values(hands[i:i + 1], Seat.DEALER) for i in range(len(hands))])
    assert not np.array_equal(whole, apart), 'if this ever holds, the note above is stale'
    assert np.abs(whole - apart).max() < TOLERANCE


# --- the objective this solver is restricted to (§5.1, §5.4) --------------------------------------

def test_a_curved_objective_is_refused(parts):
    """
    **The precondition, enforced rather than documented.** Collapsing the crib to its mean is exact
    for an affine `U` and silently wrong for any other, and a win-rate objective is the other --
    §5.4 says so directly. A caller reaching for speed with the wrong `U` gets an error, not a
    plausible number.
    """
    def curved(terms, spread, seat):
        return terms.hand + (np.asarray(spread) >= 6).astype(float)

    with pytest.raises(ValueError, match='affine'):
        bulk.Bulk(SMALL, *parts, worth=curved)


def test_an_objective_that_does_not_answer_per_score_is_refused(parts):
    with pytest.raises(ValueError, match='per crib score'):
        bulk.Bulk(SMALL, *parts, worth=lambda terms, spread, seat: 0.0)


def test_the_affine_objective_is_accepted_and_is_the_default(parts):
    got = bulk.Bulk(SMALL, *parts)
    assert got.worth is additive
    spread = np.arange(got.crib.width, dtype=np.float64)
    step = np.diff(additive(Terms(hand=0.0, play=0.0, heels=0.0), spread, Seat.DEALER))
    assert np.allclose(step, step[0]), 'the default must be affine or the guard is vacuous'


# --- the joins where a different route could drift ------------------------------------------------

def test_the_pair_table_agrees_with_the_isomorphism_everywhere(parts):
    """
    `Bulk` looks a throw class up in a 52x52 table where `Crib` calls the kernel. **Every cell**,
    because a table that agreed on most pairs would be wrong on the rest and nothing downstream
    would raise.
    """
    fast = bulk.Bulk(SMALL, *parts)
    index = crib.indexer(SMALL)
    for a, b in combinations(range(SMALL.deck), SMALL.thrown):
        assert fast._pairs[a, b] == index((a, b))
        assert fast._pairs[b, a] == fast._pairs[a, b], 'a throw is unordered'


def test_the_packed_rank_code_agrees_with_the_keep_enumeration(parts):
    """
    §6.3's play class by a packed code rather than a dict. It has to come from `holdings_of`'s own
    enumeration: that is lexicographic while `ranking.multiset_index` is colexicographic, so an
    arithmetic index would be a different ordering that agrees with `Pegging` on almost nothing.
    """
    fast = bulk.Bulk(SMALL, *parts)
    for want, hand in enumerate(holdings_of(SMALL, 0)):
        code = 0
        for rank in hand:
            code = code * SMALL.ranks + rank
        assert fast._keeps[code] == want
    assert (fast._keeps >= 0).sum() == len(holdings_of(SMALL, 0))


def test_the_cell_means_agree_with_reducing_the_distribution(parts):
    """
    `Bulk` contracts against cell means where `Crib` contracts to a distribution and reduces. The
    two are equal by linearity, which is the whole trade -- checked rather than assumed.
    """
    table = parts[0]
    fast = bulk.Bulk(SMALL, *parts)
    spread = np.arange(table.width, dtype=np.float64)
    for m in range(0, crib.classes(SMALL), 3):
        for k in range(0, table.score.shape[1], 97):
            dense = np.zeros(table.width)
            for j in range(table.score.shape[2]):
                dense[table.score[m, k, j]] += table.weight[m, k, j]
            assert fast.means[m, k] == pytest.approx(float(dense @ spread), abs=1e-5)


@pytest.mark.parametrize('size', [MINI, STANDARD])
def test_every_class_representative_indexes_back_to_its_class(size):
    """
    `sweep` walks `unindex`, so a representative that did not round-trip would silently price the
    wrong class -- and every class would still be visited exactly once, so nothing would look wrong.
    """
    got = bulk.representatives(size) if size is MINI else bulk.representatives(size)[::997]
    sizes, offsets, spans, table = iso.tables(size.dealt, size.suits, size.ranks)
    scratch = np.zeros((6, max(size.suits * size.ranks, size.ranks + size.suits)), dtype=np.int64)
    step = 1 if size is MINI else 997
    for at, hand in enumerate(got):
        assert len(set(hand.tolist())) == size.dealt, 'a holding cannot repeat a card'
        back = iso.index_of(hand, size.dealt, size.suits, size.ranks,
                            sizes, offsets, table, scratch)
        assert int(back) == at * step


# --- the sweep, and what it feeds back (§5.8) -----------------------------------------------------

def test_a_sweep_matches_choosing_one_class_at_a_time(pair):
    fast, slow = pair
    hands = bulk.representatives(SMALL)[:200]
    got = bulk.sweep(fast, Seat.DEALER, hands, batch=64)
    assert got.shape == (hands.shape[0], SMALL.thrown)
    for i, six in enumerate(hands):
        assert tuple(int(x) for x in got[i]) == slow.choose(Seat.DEALER,
                                                            tuple(int(x) for x in six))


def test_the_batch_size_does_not_change_which_throw_is_chosen(pair):
    """
    The values move in their last bits with the batch size; the *decision* must not. It survives
    because two splits are rarely within 1e-6 of each other -- so this is a statement about the
    game's margins rather than about the arithmetic, and a near-tie could in principle flip.
    """
    fast, _ = pair
    hands = bulk.representatives(SMALL)[:300]
    assert np.array_equal(bulk.sweep(fast, Seat.PONE, hands, batch=37),
                          bulk.sweep(fast, Seat.PONE, hands, batch=1024))


def test_the_induced_throw_distribution_is_one_the_crib_can_take(pair):
    """§5.8's feedback: what comes out of a sweep has to be what `opponent` goes in as."""
    fast, _ = pair
    hands = bulk.representatives(SMALL)
    got = bulk.throws_of(fast, bulk.sweep(fast, Seat.DEALER, hands))
    assert got.shape == (crib.classes(SMALL),)
    assert got.sum() == pytest.approx(1.0)
    assert (got > 0).all(), 'a class with no mass is one the next round cannot price'

    fast.crib.begin(tuple(int(c) for c in hands[0]), got)
    assert fast.crib.row((int(hands[0][0]), int(hands[0][1]))).sum() == pytest.approx(1.0)


def test_a_batch_of_the_wrong_shape_is_refused(pair):
    fast, _ = pair
    with pytest.raises(ValueError, match='a batch is'):
        fast.values(np.zeros((4, SMALL.dealt - 1), dtype=np.int64), Seat.DEALER)
    with pytest.raises(ValueError, match='a batch is'):
        fast.values(np.zeros(SMALL.dealt, dtype=np.int64), Seat.DEALER)


# --- the keep joint's dependence ------------------------------------------------------------------

@pytest.mark.parametrize('size', [MINI, STANDARD], ids=['mini', 'standard'])
def test_blocking_counts_the_realisations_a_keep_leaves(size):
    """
    `crib.available`'s correction on the keep axis. A keep takes cards out of the deck, so the
    opponent's keep has fewer ways to be dealt -- exactly `C(suits - mine, theirs) / C(suits,
    theirs)` per rank, because the suits of one rank constrain no other.
    """
    got = head.surviving(size)
    at = {keep: i for i, keep in enumerate(holdings_of(size, 0))}
    none = tuple(range(size.kept))
    assert got[at[none], at[none]] == pytest.approx(
        ((comb(size.suits - 1, 1) / comb(size.suits, 1)) ** size.kept))

    one_rank = (0,) * size.kept
    assert got[at[one_rank], at[one_rank]] == 0.0, 'a rank cannot be held twice over'
    spare = tuple(range(1, size.kept + 1))
    assert got[at[one_rank], at[spare]] == pytest.approx(1.0), 'disjoint ranks block nothing'


@pytest.mark.parametrize('size', [MINI, STANDARD], ids=['mini', 'standard'])
def test_blocking_is_symmetric_and_bounded(size):
    got = head.surviving(size)
    assert np.array_equal(got, got.T), 'who blocks whom is not a property of the seats'
    assert (got >= 0.0).all() and (got <= 1.0).all()


def test_blocking_zeroes_exactly_the_undealable_pairs():
    """
    **The mask falls out of the arithmetic rather than being a separate test.** A pair needing more
    of a rank than a deck holds gets `C(0, w) = 0` from the same product, so there is one statement
    of dealability and not two that have to agree.
    """
    size = MINI
    got = head.surviving(size)
    keeps = holdings_of(size, 0)
    counts = np.array([np.bincount(k, minlength=size.ranks) for k in keeps])
    bad = np.array([[bool((counts[i] + counts[j]).max() > size.suits)
                     for j in range(len(keeps))] for i in range(len(keeps))])
    assert np.array_equal(got == 0.0, bad)


def test_the_keep_joint_puts_no_mass_on_a_deal_that_cannot_happen(pair):
    """
    What the correction is *for*. A product of marginals gives four aces against four aces a small
    positive probability, and the head then solves a strategy at it.
    """
    fast, _ = pair
    size = fast.size
    hands = bulk.representatives(size)
    weights = bulk.cardinalities(size, hands)
    thrown = {seat: bulk.sweep(fast, seat, hands) for seat in Seat}

    loose = head.keeps_of(size, thrown, hands, weights, blocked=False)
    tight = head.keeps_of(size, thrown, hands, weights)
    bad = head.surviving(size) == 0.0

    assert loose[bad].sum() > 0.0, 'the product must put mass there, or there is nothing to fix'
    assert tight[bad].sum() == 0.0
    assert tight.sum() == pytest.approx(1.0)
    assert (tight >= 0.0).all()


def test_blocking_keeps_the_marginals_the_sweep_filled_recognisable(pair):
    """
    The dependence is a correction, not a replacement. It reshapes the joint without moving either
    marginal far -- if it did, it would be overriding what the sweep actually measured.
    """
    fast, _ = pair
    size = fast.size
    hands = bulk.representatives(size)
    weights = bulk.cardinalities(size, hands)
    thrown = {seat: bulk.sweep(fast, seat, hands) for seat in Seat}
    loose = head.keeps_of(size, thrown, hands, weights, blocked=False)
    tight = head.keeps_of(size, thrown, hands, weights)
    for axis in (0, 1):
        moved = 0.5 * np.abs(loose.sum(axis=axis) - tight.sum(axis=axis)).sum()
        assert moved < 0.15, f'axis {axis} marginal moved {moved:.3f}'


def test_a_blocked_joint_is_something_the_head_accepts(pair):
    fast, _ = pair
    size = fast.size
    hands = bulk.representatives(size)
    weights = bulk.cardinalities(size, hands)
    thrown = {seat: bulk.sweep(fast, seat, hands) for seat in Seat}
    got = head.keeps_of(size, thrown, hands, weights)

    from version_5.src.model.head import Head

    Head(size, lambda node, mine, theirs: 0.0, keeps=got).step()


def test_blocking_leaves_the_pone_marginal_exactly_where_the_sweep_put_it(pair):
    """
    `surviving` is conditional, so it is normalised per pone class and not over the grand total.

    The distinction is invisible in the joint's total and decisive for the marginal: a grand-total
    divide charges every pone class the same normaliser, so a keep that blocks the dealer heavily
    loses mass *overall* rather than only redistributing it across dealer keeps. The marginal the
    sweep counted then comes back changed by something that was only supposed to describe the
    dependence. Pinned exactly, because "close" is what the previous version was.
    """
    fast, _ = pair
    size = fast.size
    hands = bulk.representatives(size)
    weights = bulk.cardinalities(size, hands)
    thrown = {seat: bulk.sweep(fast, seat, hands) for seat in Seat}

    loose = head.keeps_of(size, thrown, hands, weights, blocked=False)
    tight = head.keeps_of(size, thrown, hands, weights)
    assert tight.sum(axis=1) == pytest.approx(loose.sum(axis=1), abs=1e-12)

    # and the dealer's is *not* preserved, which is the dependence doing its job rather than a bug:
    # conditioning on what the pone holds must change what the dealer can
    assert 0.5 * np.abs(tight.sum(axis=0) - loose.sum(axis=0)).sum() > 1e-3


def _thrown_for(size):
    hands = bulk.representatives(size)
    weights = bulk.cardinalities(size, hands)
    n = len(head.holdings_of(size, 0))
    fast = bulk.Bulk(size, crib.crib_for(size),
                     Pegging(np.zeros((n, n)), np.ones((n, n)), size), shows.table_for(size))
    return hands, weights, {seat: bulk.sweep(fast, seat, hands) for seat in Seat}


def test_a_sampled_joint_agrees_with_the_blocking_about_what_is_impossible():
    """
    Dealing and counting must find zero exactly where `surviving` computes zero.

    The two reach it by unrelated routes -- one deals hands and tallies, the other counts card
    realisations rank by rank -- so agreement is a real check on both. A pair the combinatorics rule
    out can never be dealt, and a pair it allows will be, given enough deals.
    """
    size = MINI
    hands, weights, thrown = _thrown_for(size)
    got = head.keeps_of(size, thrown, hands, weights, deals=4_000_000, seed=5)

    assert got.sum() == pytest.approx(1.0)
    assert np.array_equal(got == 0.0, head.surviving(size) == 0.0)
    assert (got.sum(axis=0) > 0).all() and (got.sum(axis=1) > 0).all()


def test_a_sampled_joint_keeps_the_marginals_the_sweep_counted():
    """
    Sampling changes the *dependence*, not what either seat keeps.

    Each marginal is an exact tally over hand classes weighted by `cardinalities`, so a sampled
    joint must reproduce it up to the deal's own noise -- if it does not, the sampler and the tally
    disagree about the policy rather than about the joint.
    """
    size = MINI
    hands, weights, thrown = _thrown_for(size)
    counted = head.keeps_of(size, thrown, hands, weights, blocked=False)
    drawn = head.keeps_of(size, thrown, hands, weights, deals=4_000_000, seed=5)
    for axis in (0, 1):
        moved = 0.5 * np.abs(counted.sum(axis=axis) - drawn.sum(axis=axis)).sum()
        assert moved < 0.05, f'axis {axis} marginal moved {moved:.4f}'


def test_sampling_refuses_a_hand_subset_rather_than_reading_past_it():
    """
    A subset is a different prior by construction, and the kernel indexes by *hand class*.

    Without this the table is shorter than the class index the sampler looks up with, which reads
    past the end of an array inside a compiled kernel -- a segmentation fault rather than an error,
    and found that way.
    """
    size = MINI
    hands, weights, thrown = _thrown_for(size)
    with pytest.raises(ValueError, match='every one of the'):
        head.keeps_of(size, {seat: rows[:40] for seat, rows in thrown.items()},
                      hands[:40], weights[:40], deals=1_000_000)

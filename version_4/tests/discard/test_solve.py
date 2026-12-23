"""
The discard fixed point (DESIGN.md §6.3).

A full solve is a minute, so most of what is here runs against a slice of the node table — enough
rows to exercise every code path, few enough to run in the suite. The full solve and its
acceptance figure are marked slow.

The checks worth having are of two kinds. **Mechanical**: the gap decomposes the way §4.6 says, the
distributions are distributions, the value function agrees with an explicit recomputation. And
**behavioural**: the solved policy has to play cribbage. The second kind is what would catch a
sign error on the crib term, which is the one bug in this module that would leave every mechanical
invariant intact while inverting the strategy.
"""
import numpy as np
import pytest

from version_4.src.discard.classes import (CLASS_SIZE, CLASSES, NUM_CLASSES, availability,
                                           blocker_counts)
from version_4.src.discard.crib import crib_ev
from version_4.src.discard.nodes import THROWS, Nodes, nodes
from version_4.src.discard.solve import (NUM_KEEPS, SIGN, SLOT, DiscardSolver, Gap, cooling)
from version_4.src.rules.seats import Seat

SLICE = 20_000


@pytest.fixture(scope='module')
def small() -> Nodes:
    """A slice of the node table — every code path, a fraction of the rows."""
    full = nodes()
    return Nodes(**{name: getattr(full, name)[:SLICE]
                    for name in ('cards', 'weight', 'throw_class', 'keep_show', 'keep_index',
                                 'keep_flush', 'heels')})


@pytest.fixture(scope='module')
def solved(small):
    return DiscardSolver(small).solve(iterations=6, verbose=False)


# --- the gap ---------------------------------------------------------------------------------------

def test_the_gap_splits_into_mixing_and_stale():
    """§4.6: the price of randomising deliberately, and everything else."""
    gap = Gap(total=0.030, mixing=0.025)
    assert gap.stale == pytest.approx(0.005)


def test_mixing_never_exceeds_the_total(solved):
    """
    Serving at a temperature cannot cost more than playing the current policy, since the softmax is
    itself a policy. If it did, `stale` would go negative and a convergence test would pass on a
    solve that had not converged.
    """
    for gap in solved.gaps.values():
        assert 0 <= gap.mixing <= gap.total + 1e-9
        assert gap.stale >= -1e-9


def test_the_gap_is_reported_for_both_seats(solved):
    assert set(solved.gaps) == set(Seat)
    assert solved.stale == max(g.stale for g in solved.gaps.values())


def test_convergence_is_judged_on_stale_not_total(solved):
    """
    Mixing is the temperature's doing and never falls below its own cost, so a tolerance on the
    total would never be met — the solver would run every iteration and report itself stuck.
    """
    stale = [step['stale'] for step in solved.history]
    assert stale[-1] < stale[0] / 10
    assert solved.history[-1]['total'] > solved.history[-1]['stale']


def test_the_gap_falls_monotonically(solved):
    stale = [step['stale'] for step in solved.history]
    assert stale == sorted(stale, reverse=True)


def test_a_node_level_gap_is_kept(solved, small):
    """§8.4 asks *where* the gap lives, not only how big it is."""
    assert solved.node_gap.shape == (2, len(small))
    assert (solved.node_gap >= -1e-6).all()


# --- the schedule ------------------------------------------------------------------------------------

def test_the_schedule_cools():
    """
    Standard temperature (§11.1): larger is flatter, so annealing means the number goes *down*.
    v3 wrote the same schedule as a sharpness, which ran the other way.
    """
    temperatures = [cooling(i) for i in range(8)]
    assert temperatures == sorted(temperatures, reverse=True)
    assert temperatures[0] == 1.0
    assert all(t > 0 for t in temperatures)


# --- distributions ---------------------------------------------------------------------------------------

def test_the_throw_distribution_is_a_distribution(solved):
    assert solved.throw_dist.shape == (2, NUM_CLASSES)
    assert np.allclose(solved.throw_dist.sum(axis=1), 1.0)
    assert (solved.throw_dist >= 0).all()


def test_the_keep_prior_is_a_distribution(solved):
    assert solved.keep_dist.shape == (NUM_KEEPS, 2)
    assert np.allclose(solved.keep_dist.sum(axis=0), 1.0)
    assert (solved.keep_dist >= 0).all()


def test_the_policy_is_a_distribution_over_the_fifteen_throws(solved, small):
    assert solved.weights.shape == (2, len(small), len(THROWS))
    assert np.allclose(solved.weights.sum(axis=2), 1.0, atol=1e-5)


def test_the_flush_marginal_is_a_probability(solved):
    assert solved.keep_flush.shape == (NUM_KEEPS, 2)
    assert (solved.keep_flush >= 0).all() and (solved.keep_flush <= 1).all()


# --- the value function ------------------------------------------------------------------------------------

def test_values_match_an_explicit_recomputation(small):
    """
    The vectorized path against the same arithmetic written out. Catches a transposed crib matrix
    or a mis-taken diagonal, neither of which disturbs any other invariant here.
    """

    solver = DiscardSolver(small)
    peg = np.zeros((NUM_KEEPS, 2), dtype=np.float32)
    prior = CLASS_SIZE / CLASS_SIZE.sum()
    matrix = crib_ev()

    for seat in Seat:
        fast = solver.values(0, 2, seat, prior, peg)
        for row in range(2):
            weights = prior * blocker_counts(
                availability(small.cards[row][None].astype(np.int64)))[0] / CLASS_SIZE
            weights = weights / weights.sum()
            for slot in range(len(THROWS)):
                crib = float(weights @ matrix[small.throw_class[row, slot]])
                want = (small.keep_show[row, slot] + SIGN[seat] * (crib + small.heels[row]))
                assert fast[row, slot] == pytest.approx(want, abs=2e-3)


def test_the_crib_points_at_the_dealer():
    """
    The one sign in this module, and the bug it would cause is invisible to every other test here:
    a solver that inverted it would converge, satisfy every invariant, and play backwards.
    """
    assert SIGN[Seat.DEALER] > 0 > SIGN[Seat.PONE]
    assert SLOT[Seat.PONE] != SLOT[Seat.DEALER]


def test_a_dealer_values_a_hand_above_a_pone(small):
    """Same cards, same throws — the crib and heels are simply worth more to whoever scores them."""
    solver = DiscardSolver(small)
    peg = np.zeros((NUM_KEEPS, 2), dtype=np.float32)
    prior = CLASS_SIZE / CLASS_SIZE.sum()
    dealer = solver.values(0, 200, Seat.DEALER, prior, peg).max(axis=1)
    pone = solver.values(0, 200, Seat.PONE, prior, peg).max(axis=1)
    assert (dealer > pone).all()


# --- the acceptance ------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_the_full_solve_reaches_the_recorded_gap():
    """
    §18.2's acceptance for M4, on the full node table. Recorded in §6.3: stale settles near 0.001
    with `peg_ev` zero, comfortably inside v3's 0.005.
    """
    result = DiscardSolver().solve(verbose=False)
    assert result.stale < 0.005


@pytest.mark.slow
def test_the_dealer_throws_fives_and_the_pone_does_not():
    """
    The sharpest known fact about cribbage discard play, and it is *emergent* here — nothing in the
    solver mentions fives. A crib sign error would invert this while leaving the solve converged.
    """

    result = DiscardSolver().solve(verbose=False)
    fives = next(i for i, c in enumerate(CLASSES) if c.low == c.high == 4)
    dealer = result.throw_dist[SLOT[Seat.DEALER]][fives]
    pone = result.throw_dist[SLOT[Seat.PONE]][fives]
    assert dealer > 20 * pone

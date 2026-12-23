"""
The lattice sweep, its invariants, and the oracle it has to agree with (DESIGN.md §8.1, §8.5).

Three layers, weakest to strongest:

  * **worked cases** — a deterministic kernel on a five-point board, where `W` can be read off by
    hand. If these fail the recursion is wrong in a way no amount of aggregate agreement would show;
  * **an independent recursion** — the same formula written as memoised recursion rather than as a
    descending sweep. This is what checks §8.1's fourth invariant, that every successor is already
    computed when it is read: a recursion cannot get the order wrong, so a disagreement means the
    loop bounds did;
  * **the measured oracle** (§8.5) — whole games played through `rules/hand.py`, sharing no code
    with this module and assuming nothing about hands being atomic. §7.4's rule is that a
    measurement path needs something that does not share its mistakes, and this is the only thing
    here that qualifies.

The sweep is sized for the real board but takes `target` as a parameter, so a toy game lives in the
top-left corner of the same arrays the real one uses — the code under test is the shipping code.
"""
from functools import lru_cache

import numpy as np
import pytest

from version_4.src.lattice import sweep as module
from version_4.src.lattice.state import SEAT_SLOTS
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram.histogram import Origin, ScoreHistogram

TINY = 5


def toy(outcomes):
    """A kernel from `(Δ_pone, Δ_dealer, probability)` triples."""
    pone, dealer, probability = (np.array(column) for column in zip(*outcomes))
    return ScoreHistogram(pone=pone, dealer=dealer, probability=probability.astype(float),
                          origin=Origin('toy', len(outcomes), 0))


def flat(value=0.5):
    """A race table that always gives the hero `value` of the terminal mass."""
    return np.full((2, module.SCORES + 2, module.SCORES + 2), value)


def reference(outcomes, target, share):
    """
    `W` by memoised recursion — the same formula, deliberately not the same control flow.

    The sweep's correctness rests on visiting states in descending score sum so every successor is
    already written. A recursion cannot make that mistake, so it is the right thing to compare
    against for that specific invariant.
    """
    @lru_cache(maxsize=None)
    def value(hero, villain, slot):
        wants_hero, wants_villain = target - hero, target - villain
        carried = 0.0
        total = 0.0
        for pone, dealer, probability in outcomes:
            took_hero, took_villain = (dealer, pone) if slot == 1 else (pone, dealer)
            if took_hero < wants_hero and took_villain < wants_villain:
                carried += probability
                total += probability * value(hero + took_hero, villain + took_villain, 1 - slot)
        return total + (1.0 - carried) * share[slot, wants_hero, wants_villain]
    return value


# --- worked cases ---------------------------------------------------------------------------------

def test_a_hand_the_hero_always_wins_outright():
    """One outcome, giving the hero the whole board: `W` is 1 everywhere it is defined."""
    kernel = toy([(TINY, 0, 1.0)])
    result = module.sweep(kernel, race=None, credit=1.0, target=TINY)
    assert result.win[:TINY, :TINY, SEAT_SLOTS.index(Seat.PONE)] == pytest.approx(1.0)


def test_a_hand_the_villain_always_wins_outright():
    kernel = toy([(0, TINY, 1.0)])
    result = module.sweep(kernel, race=None, credit=0.0, target=TINY)
    assert result.win[:TINY, :TINY, SEAT_SLOTS.index(Seat.PONE)] == pytest.approx(0.0)


def test_the_race_decides_when_everyone_crosses():
    """
    With every outcome terminal, `W` is exactly the race table — no continuation to dilute it.
    A wrong seat index here would show up as the complement.
    """
    kernel = toy([(TINY, TINY, 1.0)])
    result = module.sweep(kernel, race=None, credit=0.3, target=TINY)
    assert result.win[0, 0, SEAT_SLOTS.index(Seat.PONE)] == pytest.approx(0.3)
    assert result.win[0, 0, SEAT_SLOTS.index(Seat.DEALER)] == pytest.approx(0.3)


def test_a_deterministic_race_walks_the_board():
    """
    Pone takes one a hand, dealer two, nobody ever crosses early. From 0-0 on a five-point board
    the dealer reaches 5 first, and the hero holding the deal wins with certainty.
    """
    kernel = toy([(1, 2, 1.0)])
    result = module.sweep(kernel, race=None, credit=0.0, target=TINY)
    assert result.win[0, 0, SEAT_SLOTS.index(Seat.DEALER)] == pytest.approx(1.0)
    assert result.win[0, 0, SEAT_SLOTS.index(Seat.PONE)] == pytest.approx(0.0)


# --- the independent recursion ---------------------------------------------------------------------

@pytest.mark.parametrize('outcomes', [
    [(1, 2, 0.5), (3, 1, 0.5)],
    [(1, 1, 0.25), (2, 4, 0.25), (5, 1, 0.25), (1, 6, 0.25)],
    [(2, 1, 0.1), (1, 3, 0.4), (4, 4, 0.2), (1, 1, 0.3)],
], ids=['two', 'four', 'skewed'])
def test_the_sweep_matches_a_memoised_recursion(outcomes):
    """§8.1's ordering invariant: a recursion cannot read a successor before computing it."""
    share = flat(0.37)
    kernel = toy(outcomes)
    got = module.sweep(kernel, race=_race_from(share), target=TINY)
    want = reference(outcomes, TINY, share)
    for hero in range(TINY):
        for villain in range(TINY):
            for slot in range(2):
                assert got.win[hero, villain, slot] == pytest.approx(want(hero, villain, slot))


class _race_from:
    """Minimal stand-in exposing the one method `sweep` asks of a race table."""

    def __init__(self, share):
        self._share = share

    def share(self):
        return self._share


# --- invariants -----------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def kernel():
    with np.load('version_4/resources/models/kernel.npz', allow_pickle=False) as data:
        return ScoreHistogram(pone=data['pone'], dealer=data['dealer'],
                              probability=data['probability'],
                              origin=Origin(str(data['policy']), int(data['samples']),
                                            int(data['seed'])))


@pytest.fixture(scope='module')
def race():
    from version_4.src.score_histogram import ordered
    return ordered.load('version_4/resources/models/ordered_race.npz')


@pytest.fixture(scope='module')
def solved(kernel, race):
    return module.sweep(kernel, race=race)


def test_every_invariant_holds(solved):
    """§8.1's table, all four, as one call that raises rather than reports."""
    module.check(solved)


def test_w_is_a_probability(solved):
    assert (solved.win >= 0).all() and (solved.win <= 1).all()


def test_the_zero_sum_identity_holds(solved):
    """§4.4, the invariant that catches the seat/role confusion behind seven v3 bugs."""
    assert solved.antisymmetry < 1e-9


def test_w_is_monotone_in_both_scores(solved):
    assert solved.violations == 0


def test_a_kernel_that_is_not_a_distribution_is_refused(kernel):
    """
    `ScoreHistogram` will not hold un-normalised mass, so this can only arrive duck-typed — which
    is exactly the case the sweep's own guard is for. Missing mass would silently depress every
    `W` toward zero rather than fail, so it is worth refusing twice.
    """
    class Leaky:
        pone, dealer = kernel.pone, kernel.dealer
        probability = kernel.probability * 0.9
        origin = kernel.origin

    with pytest.raises(ValueError, match='mass'):
        module.sweep(Leaky())


def test_the_seat_columns_are_not_transposed(kernel):
    """
    `deltas` is the one place `K`'s pone/dealer columns meet the hero's side. The dealer scores
    more than the pone, so a transpose here is visible in the means and nowhere else.
    """
    hero, villain = module.deltas(kernel)
    weight = kernel.probability
    pone_slot = SEAT_SLOTS.index(Seat.PONE)
    assert np.average(hero[pone_slot], weights=weight) < np.average(villain[pone_slot],
                                                                   weights=weight)
    assert np.array_equal(hero[pone_slot], villain[SEAT_SLOTS.index(Seat.DEALER)])


# --- against the oracle ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def measured():
    from version_4.src.lattice.empirical import load
    return load('version_4/resources/models/empirical_w.npz')


def test_the_sweep_agrees_with_measured_w_at_the_opening(solved, measured):
    """
    `W(0, 0, dealer)` from two routes that share no code — the sweep's headline number and §6.2's
    entire gate reading.
    """
    error = measured.standard_error()[0, 0, SEAT_SLOTS.index(Seat.DEALER)]
    assert abs(solved.opening - measured.win_rate[0, 0, 1]) < max(10 * error, 0.005)


def test_the_sweep_agrees_with_measured_w_across_the_lattice(solved, measured):
    """
    Not only at the root: agreement there could survive errors that cancel. This asks the whole
    well-measured lattice, including the endgame corner where the atomic-hand abstraction is at its
    weakest and where §8.1.1's race table is what makes the answer available at all.
    """
    dense = measured.visits >= 2_000
    assert dense.sum() > 10_000
    gap = np.abs(solved.win - measured.win_rate)[dense]
    assert gap.mean() < 0.02
    assert np.sqrt((gap ** 2).mean()) < 0.05


def test_resolving_the_race_beats_assuming_it_away(kernel, race, measured):
    """
    §8.1 assumed both-cross mass negligible. It is not, and this records the size of the fix so it
    cannot silently regress: the race table must beat every flat credit, including the best one.
    """
    dense = measured.visits >= 2_000
    resolved = module.sweep(kernel, race=race)
    exact = np.sqrt((((resolved.win - measured.win_rate)[dense]) ** 2).mean())
    for credit in (0.0, 0.25, 0.5, 0.75, 1.0):
        flat_ = module.sweep(kernel, race=None, credit=credit)
        assert exact < np.sqrt((((flat_.win - measured.win_rate)[dense]) ** 2).mean())

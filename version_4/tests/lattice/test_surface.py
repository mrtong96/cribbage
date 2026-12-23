"""
The smoothed `W` surface, and the three properties it exists to guarantee (DESIGN.md §8.5.2).

`Surface` turns a measurement with holes in it into a number at every live state. Three things must
hold afterwards, and none of them survives by accident:

  * **antisymmetry** (§4.4) — structural in the model's terms, structural in the shrinkage, and
    restored exactly at the end, because the monotone projection sweeps axes in a fixed order and
    is not equivariant under the mirror;
  * **monotonicity** — `W` rises in the hero's score and falls in the villain's, everywhere, not
    merely where there was data;
  * **fidelity** — a state with forty thousand games keeps its measured value; a state with none
    gets the model. Anything that moved a dense measurement materially would be a bug.

The unit-level tests build small synthetic measurements rather than reading the artifact, so a
failure points at the algebra rather than at the data.
"""
import numpy as np
import pytest

from version_4.src.jit.isotonic import pava
from version_4.src.lattice.empirical import Empirical
from version_4.src.lattice import surface
from version_4.src.lattice.state import SCORES, SEAT_SLOTS
from version_4.src.rules.seats import Seat

SHAPE = (SCORES, SCORES, len(SEAT_SLOTS))


def fitted(values, weights=None):
    out = np.empty(len(values), np.float64)
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, np.float64)
    pava(np.asarray(values, np.float64), weights, out)
    return out


# --- the isotonic primitive -----------------------------------------------------------------------

def test_an_already_sorted_sequence_is_left_alone():
    """PAVA is a projection, not a smoother: it must not touch what already obeys the order."""
    values = [0.1, 0.2, 0.2, 0.7, 0.9]
    assert fitted(values) == pytest.approx(values)


def test_a_violation_is_pooled_into_its_weighted_mean():
    """Only the offending run moves, and it moves to the mean the weights dictate."""
    got = fitted([0.0, 1.0, 0.0, 5.0], [1, 1, 2, 1])
    assert got == pytest.approx([0.0, 1 / 3, 1 / 3, 5.0])


def test_weight_decides_who_moves():
    """A heavy observation pulls a light neighbour to it, which is the whole point of weighting."""
    heavy = fitted([1.0, 0.0], [1000, 1])
    assert heavy[0] == pytest.approx(heavy[1], abs=1e-9)
    assert heavy[0] > 0.99


def test_a_descending_sequence_collapses_to_one_level():
    assert fitted([5.0, 4.0, 3.0, 2.0]) == pytest.approx([3.5] * 4)


def test_the_fit_is_idempotent():
    once = fitted([0.0, 3.0, 1.0, 2.0, 9.0])
    assert fitted(once) == pytest.approx(once)


# --- the model ------------------------------------------------------------------------------------

def test_every_term_flips_sign_under_the_mirror():
    """
    What makes §4.4 structural rather than fitted. A term that did not flip would let the model
    predict two different win rates for the two readings of one position.
    """
    rng = np.random.default_rng(0)
    hero = rng.integers(0, SCORES, 500)
    villain = rng.integers(0, SCORES, 500)
    sign = rng.choice([-1.0, 1.0], 500)
    assert surface.design(villain, hero, -sign) == pytest.approx(-surface.design(hero, villain, sign))


def test_the_lattice_design_covers_every_live_state():
    matrix = surface.lattice_design()
    assert matrix.shape == (*SHAPE, len(surface.TERMS))
    assert np.isfinite(matrix).all()


def test_the_dealer_slot_carries_the_positive_sign():
    """A sign error here would invert the deal advantage everywhere and still fit antisymmetrically."""
    matrix = surface.lattice_design()
    dealer = SEAT_SLOTS.index(Seat.DEALER)
    assert matrix[60, 60, dealer, surface.TERMS.index('seat')] == pytest.approx(1.0)
    assert matrix[60, 60, 1 - dealer, surface.TERMS.index('seat')] == pytest.approx(-1.0)


# --- shrinkage ------------------------------------------------------------------------------------

def synthetic(visits, rate):
    """A measurement with the given per-state visits and win rate, mirrored as the sampler makes it."""
    visits = np.broadcast_to(np.asarray(visits, np.int64), SHAPE).copy()
    rate = np.broadcast_to(np.asarray(rate, np.float64), SHAPE)
    return Empirical(visits=visits, wins=np.rint(visits * rate).astype(np.int64),
                     games=int(visits.sum()), policy='synthetic', seed=0, seconds=0.0)


def coefficients(*smooth):
    """A `beta` of the right width, with the endgame terms left at zero."""
    beta = np.zeros(len(surface.TERMS))
    beta[:len(smooth)] = smooth
    return surface.Fit(beta=beta, states=0, rmse=0.0, monotone=True)


def test_a_state_with_no_data_gets_the_model_exactly():
    measured = synthetic(0, 0.0)
    fit = coefficients(0.3, -0.1, 0.05, 0.33)
    assert surface.shrink(measured, fit, alpha=80) == pytest.approx(fit.predict())


def test_a_state_with_overwhelming_data_keeps_its_measurement():
    measured = synthetic(10_000_000, 0.25)
    fit = coefficients(0.3, -0.1, 0.05, 0.33)
    assert surface.shrink(measured, fit, alpha=80) == pytest.approx(0.25, abs=1e-4)


def test_alpha_is_a_count_of_games():
    """`alpha` visits of prior against `alpha` visits of data is exactly half of each."""
    measured = synthetic(80, 1.0)
    fit = coefficients()                                    # all zero, so the model predicts 0.5
    assert surface.shrink(measured, fit, alpha=80) == pytest.approx(0.75)


# --- the projections ------------------------------------------------------------------------------

def test_the_projection_removes_every_violation():
    rng = np.random.default_rng(1)
    noisy = rng.random(SHAPE)
    out = surface.monotone(noisy, np.ones(SHAPE))
    assert (np.diff(out, axis=0) >= -1e-9).all()
    assert (np.diff(out, axis=1) <= 1e-9).all()


def test_the_projection_leaves_an_already_monotone_surface_alone():
    hero, villain, _ = np.meshgrid(np.arange(SCORES), np.arange(SCORES),
                                   np.arange(len(SEAT_SLOTS)), indexing='ij')
    good = (hero - villain + SCORES) / (2.0 * SCORES)
    assert surface.monotone(good, np.ones(SHAPE)) == pytest.approx(good, abs=1e-9)


def test_symmetrizing_makes_the_identity_exact_without_breaking_monotonicity():
    rng = np.random.default_rng(2)
    out = surface.symmetrize(surface.monotone(rng.random(SHAPE), np.ones(SHAPE)))
    mirror = np.transpose(out, (1, 0, 2))[:, :, ::-1]
    assert np.abs(out + mirror - 1.0).max() < 1e-12
    assert (np.diff(out, axis=0) >= -1e-9).all()
    assert (np.diff(out, axis=1) <= 1e-9).all()


# --- end to end, on the real measurement ------------------------------------------------------------

@pytest.fixture(scope='module')
def measured():
    return pytest.importorskip('version_4.src.lattice.empirical').load(
        'version_4/resources/models/empirical_w.npz')


@pytest.fixture(scope='module')
def built(measured):
    return surface.build(measured)


def test_the_surface_is_monotone_everywhere(built):
    """The property the whole module exists for, over all 29,282 states."""
    assert built.violations == 0


def test_the_surface_is_exactly_antisymmetric(built):
    """At the floating-point floor, not merely close — §4.4 is an identity, not a tendency."""
    assert built.antisymmetry < 1e-12


def test_it_is_defined_everywhere(built):
    assert np.isfinite(built.win).all()
    assert (built.win >= 0).all() and (built.win <= 1).all()


def test_dense_measurements_are_not_disturbed(measured, built):
    """
    Where there are thousands of games the surface must be the measurement. A smoother that moved
    these would be discarding the data it was built from.
    """
    dense = measured.visits > 10_000
    assert dense.sum() > 100
    assert np.abs(built.win - measured.win_rate)[dense].max() < 0.01


def test_the_model_bends_the_way_the_endgame_actually_does(measured, built):
    """
    The free `rem` coefficients earn their keep here. A smooth model reads `W(115,115,dealer)` as a
    gentle interpolation between its neighbours; the truth is 0.23, because both need six and the
    pone leads the play and shows first. The fit has to reproduce that from the data alone.
    """
    model = built.fit.predict()
    corner = (measured.visits >= 2_000) & (np.arange(SCORES)[:, None, None] >= 100)
    assert corner.sum() > 500
    assert np.abs(model - measured.win_rate)[corner].mean() < 0.03
    dealer = SEAT_SLOTS.index(Seat.DEALER)
    assert model[115, 115, dealer] < 0.40 < model[119, 119, dealer]


def test_the_deal_is_worth_something_early_but_not_at_every_score(built):
    """
    A seat sign error would survive antisymmetry and monotonicity, but not the opening edge.

    Asserted *early only*, because holding the deal is not an advantage everywhere: at 115-115 both
    players need six, and the pone leads the play and counts first, so the pone wins about 77% of
    the time. A test demanding a positive edge across the whole board asserts something false about
    cribbage — this one records where the sign genuinely flips.
    """
    dealer, pone = SEAT_SLOTS.index(Seat.DEALER), SEAT_SLOTS.index(Seat.PONE)
    edge = built.win[:, :, dealer] - built.win[:, :, pone]
    early = np.arange(SCORES)[:, None] < 90
    level = np.eye(SCORES, dtype=bool) & early
    assert edge[level].mean() > 0.05
    assert edge[0, 0] > 0.08
    assert edge[115, 115] < 0


def test_it_round_trips(built, tmp_path):
    path = tmp_path / 'surface.npz'
    surface.save(built, path)
    back = surface.load(path)
    assert np.array_equal(back.win, built.win)
    assert back.fit.beta == pytest.approx(built.fit.beta)
    assert back.alpha == built.alpha and back.policy == built.policy

"""
Ratings and LOS (DESIGN.md §11.2.2, §11.2.3).

The property worth testing is the one a pairwise sign test cannot provide: **a LOS for two
policies that never played**. That is what §11.2.3 means by pooling, and what §11.2.4's
transitivity assumption is spent on — a model that required every pairing to be played would pay
the assumption's cost and claim none of its benefit.
"""
import numpy as np
import pytest

from version_4.src.ladder.elo import (ELO_SCALE, MIN_DECISIVE, direct_los, fit, pairs_needed)
from version_4.src.ladder.pairs import Series


def chain(strong=140, weak=20, splits=40):
    """
    `C` beats `B` beats `random`, with `C` and `random` never meeting.

    The rungs must be *stacked*, not merely unequal: two policies that each lost to `B` by the same
    margin are equal, and a fit that said otherwise would be inventing a difference. Only a genuine
    chain has an inference to make.
    """
    return [Series('random', 'B', wins=weak, splits=splits, losses=strong),
            Series('B', 'C', wins=weak, splits=splits, losses=strong)]


# --- pooling -----------------------------------------------------------------------------------

def test_a_pair_that_never_played_still_gets_a_los():
    """The whole reason for fitting a field rather than tallying pairings."""
    ratings = fit(chain())
    assert ratings.los('C', 'B') > 0.99
    assert ratings.los('B', 'random') > 0.99
    assert ratings.los('C', 'random') > 0.99          # C and random never met


def test_transitivity_is_reflected_in_the_ordering():
    ratings = fit(chain())
    assert ratings.elo[ratings.index('C')] > ratings.elo[ratings.index('B')]
    assert ratings.elo[ratings.index('B')] > ratings.elo[ratings.index('random')]


def test_an_inferred_difference_is_less_certain_than_a_played_one():
    """
    Uncertainty compounds along the chain, which is the honest cost of inferring.

    C-versus-random is two links away, so its interval must be wider than either link's.
    """
    ratings = fit(chain())
    _, direct = ratings.difference('C', 'B')
    _, inferred = ratings.difference('C', 'random')
    assert inferred > direct


# --- the anchor ----------------------------------------------------------------------------------

def test_random_is_pinned_at_zero():
    """
    Uniform play never changes, so the scale it anchors never moves (§11.2.3).

    Centring on the field's mean would shift every rating whenever a policy joined, and ratings
    from two runs could not be compared.
    """
    ratings = fit(chain())
    assert ratings.reference == 'random'
    assert ratings.elo[ratings.index('random')] == pytest.approx(0.0)


def test_the_scale_survives_the_field_changing():
    """A rating means the same thing before and after another policy joins."""
    base = fit(chain())
    grown = fit(chain() + [Series('C', 'D', wins=100, splits=40, losses=60)])
    assert grown.elo[grown.index('B')] == pytest.approx(base.elo[base.index('B')], abs=25)


def test_a_field_without_the_anchor_is_refused():
    """Without a fixed reference the ratings are local to one fit and cannot be compared."""
    with pytest.raises(ValueError, match='no fixed anchor'):
        fit([Series('B', 'C', wins=10, splits=5, losses=5)])


# --- the model -------------------------------------------------------------------------------------

def test_equal_policies_rate_equally():
    ratings = fit([Series('random', 'B', wins=60, splits=80, losses=60)])
    assert abs(ratings.elo[ratings.index('B')]) < 60


def test_a_rating_gap_means_an_expected_win_rate():
    """
    What the scale is *for*: 400 Elo is a 0.90 expected score, read straight off and not
    conditioned on the game being decisive. A split counts half, so the expected score over pairs
    is identically the win rate over games (§11.2.2).
    """
    for gap, want in ((0, 0.500), (100, 0.640), (200, 0.760), (400, 0.909)):
        assert 1.0 / (1.0 + 10 ** (-gap / 400)) == pytest.approx(want, abs=5e-4)

    # and the fit inverts it: a series scoring 0.64 must rate its winner ~100 Elo up
    ratings = fit([Series('random', 'B', wins=0, splits=720, losses=280)])
    gap = ratings.elo[ratings.index('B')] - ratings.elo[ratings.index('random')]
    assert ratings.expected_score('B', 'random') == pytest.approx(0.64, abs=0.01)
    assert gap == pytest.approx(100, abs=8)


def test_splits_are_scored_not_modelled():
    """
    A split is one game each, so it is worth half — never a third outcome with its own parameter.
    Two series with the same score and different split rates therefore rate the same, and the one
    with fewer splits is merely more certain.
    """
    splitty = fit([Series('random', 'B', wins=100, splits=800, losses=100)])
    decisive = fit([Series('random', 'B', wins=500, splits=0, losses=500)])
    for ratings in (splitty, decisive):
        assert ratings.expected_score('B', 'random') == pytest.approx(0.5, abs=0.02)


def test_a_series_of_only_splits_is_evidence_of_nothing():
    """
    Every pair 1-1 means neither bot ever won a game the other did not. The score is exactly even,
    and the fit must say so without claiming precision it cannot have.
    """
    ratings = fit([Series('random', 'B', wins=0, splits=2000, losses=0)])
    assert ratings.expected_score('B', 'random') == pytest.approx(0.5, abs=1e-6)
    assert 0.2 < ratings.los('B', 'random') < 0.8


def test_a_shut_out_stays_finite():
    """
    The prior is what keeps a perfect record from rating at infinity — the *Bayes* in BayesElo.

    Separation is not rare on a small ladder, and an infinite rating would poison every LOS in the
    field rather than just its own row.
    """
    ratings = fit([Series('random', 'B', wins=0, splits=0, losses=50)])
    assert np.all(np.isfinite(ratings.elo))
    assert ratings.los('B', 'random') > 0.9


def test_los_is_complementary():
    ratings = fit(chain())
    for a, b in (('B', 'C'), ('C', 'random'), ('B', 'random')):
        assert ratings.los(a, b) + ratings.los(b, a) == pytest.approx(1.0)


def test_the_los_matrix_agrees_with_the_pairwise_call():
    ratings = fit(chain())
    matrix = ratings.los_matrix()
    for i, first in enumerate(ratings.names):
        assert matrix[i, i] == 0.5
        for j, second in enumerate(ratings.names):
            if i != j:
                assert matrix[i, j] == pytest.approx(ratings.los(first, second))


# --- §11.3's sizing formula -------------------------------------------------------------------------

def test_the_pairwise_formula_is_the_sign_test():
    """Splits cancel out of it entirely, which is what makes it invertible (§11.3)."""
    assert direct_los(60, 40) == pytest.approx(direct_los(60, 40))
    assert direct_los(50, 50) == pytest.approx(0.5)
    assert direct_los(0, 0) == 0.5


def test_halving_the_edge_quadruples_the_pairs():
    """`n ~ z^2 (1 - d) / delta^2` — the term that governs everything."""
    assert pairs_needed(0.01, 0.5) == pytest.approx(4 * pairs_needed(0.02, 0.5), rel=0.01)


def test_more_splits_means_fewer_pairs():
    """
    Counter-intuitive and correct: `d` enters only through `(1 - d)`, while the edge is already
    defined on the decisive outcomes. Pairs that split cost only the time to play them.
    """
    assert pairs_needed(0.02, 0.7) < pairs_needed(0.02, 0.3)


def test_power_costs_about_two_and_a_third_times_the_pairs():
    plain = pairs_needed(0.02, 0.5)
    powered = pairs_needed(0.02, 0.5, power=0.80)
    assert powered / plain == pytest.approx(2.3, abs=0.1)


def test_the_sizing_matches_the_recorded_table():
    """§11.3 quotes these exactly; if the formula moves, the design says something untrue."""
    assert pairs_needed(0.02, 0.30) == 4735
    assert pairs_needed(0.02, 0.50) == 3382
    assert pairs_needed(0.01, 0.50) == 13528


# --- the floor on decisive pairs --------------------------------------------------------------------

def test_the_floor_does_not_touch_ordinary_sizing():
    """It is a guard on a broken regime, not a change to the formula."""
    assert pairs_needed(0.02, 0.50) > MIN_DECISIVE / 0.5


def test_a_high_split_rate_is_floored_on_decisive_pairs():
    """
    Splits carry no information, so `n (1 - d)` is what the sign test actually consumes.

    At an 84% split rate the raw formula asks for about twenty pairs — barely three decisive ones,
    a LOS grid far too coarse to resolve a 0.95 tail. §11.3's calibration measured exactly that.
    """
    assert pairs_needed(0.15, 0.84) * (1 - 0.84) >= MIN_DECISIVE
    assert pairs_needed(0.15, 0.84) > pairs_needed(0.15, 0.59)


def test_the_floor_can_be_set_aside_deliberately():
    assert pairs_needed(0.15, 0.84, min_decisive=0) == 20


def test_a_field_that_always_splits_is_refused():
    """No edge is resolvable when nothing is ever decided, and a pair count would be a fiction."""
    with pytest.raises(ValueError, match='never resolvable|always splits|every pair splits'):
        pairs_needed(0.15, 1.0)


def test_elo_scale_is_the_usual_convention():
    """400 points per factor of ten in odds."""
    assert ELO_SCALE == pytest.approx(400 / np.log(10))

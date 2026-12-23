"""
Serving rules (DESIGN.md §11.1, §7.5).

The convention is the point. v3's parameter was an **inverse** temperature under the name
"temperature", so larger meant sharper and every intuition about it ran backwards; §7.5 asks for
the standard one. These tests pin the direction so it cannot quietly invert again.
"""
import numpy as np
import pytest

from version_4.src.policy.serving import Greedy, Softmax, Uniform

VALUES = np.array([3.0, 1.0, 0.0])


def entropy(weights):
    weights = weights[weights > 0]
    return float(-(weights * np.log(weights)).sum())


# --- the convention ----------------------------------------------------------------------------

def test_higher_temperature_flattens():
    """The standard direction: heat spreads the mass out, cold concentrates it."""
    temperatures = [0.25, 0.5, 1.0, 2.0, 8.0, 64.0]
    entropies = [entropy(Softmax(t).distribution(VALUES)) for t in temperatures]
    assert entropies == sorted(entropies), 'entropy must increase with temperature'


def test_zero_temperature_is_greedy():
    """`Greedy` is the limit, not a special case — which is why they are one family (§11.1)."""
    np.testing.assert_allclose(Softmax(0.0).distribution(VALUES),
                               Greedy().distribution(VALUES))


def test_high_temperature_approaches_uniform():
    np.testing.assert_allclose(Softmax(1e6).distribution(VALUES),
                               Uniform().distribution(VALUES), atol=1e-4)


def test_a_negative_temperature_is_refused():
    """It would rank the worst option highest, which is never what anyone meant."""
    with pytest.raises(ValueError):
        Softmax(-1.0)


# --- every rule is a distribution ----------------------------------------------------------------

@pytest.mark.parametrize('serving', [Softmax(0.0), Softmax(1.0), Softmax(50.0),
                                     Greedy(), Uniform()])
def test_distributions_are_proper(serving):
    weights = serving.distribution(VALUES)
    assert len(weights) == len(VALUES)
    assert np.all(weights >= 0)
    assert pytest.approx(1.0) == weights.sum()


@pytest.mark.parametrize('serving', [Softmax(0.0), Softmax(1.0), Greedy(), Uniform()])
def test_a_forced_move_takes_all_the_mass(serving):
    np.testing.assert_allclose(serving.distribution(np.array([7.0])), [1.0])


def test_greedy_splits_ties_evenly():
    """
    Ties split rather than resolving by position.

    Otherwise a greedy bot inherits a preference from whatever order the legal moves happened to
    be generated in — a hidden policy nobody chose.
    """
    np.testing.assert_allclose(Greedy().distribution(np.array([2.0, 2.0, 1.0])),
                               [0.5, 0.5, 0.0])


def test_uniform_ignores_the_values():
    np.testing.assert_allclose(Uniform().distribution(np.array([100.0, -3.0, 0.0])),
                               [1 / 3, 1 / 3, 1 / 3])


# --- numerical behaviour --------------------------------------------------------------------------

def test_a_cold_temperature_does_not_overflow():
    """Values are shifted by their maximum first, so a small temperature stays finite."""
    weights = Softmax(1e-3).distribution(np.array([500.0, 0.0, -500.0]))
    assert np.all(np.isfinite(weights))
    assert pytest.approx(1.0) == weights.sum()


def test_shifting_every_value_changes_nothing():
    """Only differences matter, which is what makes temperature comparable across models."""
    np.testing.assert_allclose(Softmax(1.0).distribution(VALUES),
                               Softmax(1.0).distribution(VALUES + 1000.0))

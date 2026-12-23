"""
The crib matrix (DESIGN.md §6.3).

`CRIB_EV[mine, theirs]` is the only part of a discard whose value the thrower does not control, so
it is also the only part a fixed point is needed for. Three properties make it trustworthy:
symmetry, because a crib does not record who threw what; completeness, because a hole would read
as a zero rather than as an error; and agreement with the engine on a cell computed by hand.
"""
import numpy as np
import pytest

from version_4.src.discard.classes import CLASSES, NUM_CLASSES, class_index
from version_4.src.discard.crib import SPLITS, crib_counts, crib_ev, crib_holdings
from version_4.src.rules.cards import DECK, position
from version_4.src.rules.showtable import NUM_HOLDINGS, holding_index


def fives_class():
    return next(i for i, c in enumerate(CLASSES) if c.low == c.high == 4)


# --- shape and symmetry --------------------------------------------------------------------------

def test_the_matrix_is_square_over_the_classes():
    assert crib_ev().shape == (NUM_CLASSES, NUM_CLASSES)


def test_the_crib_does_not_record_who_threw_what():
    """Symmetry is a property of the object, not of the build — so it is asserted, not assumed."""
    assert np.allclose(crib_ev(), crib_ev().T)
    assert np.array_equal(crib_counts(), crib_counts().T)


def test_every_cell_is_reachable():
    """
    A missing cell would be indistinguishable from a crib worth nothing, which is the worst
    possible failure mode for a table a solver multiplies a distribution against.
    """
    assert (crib_counts() > 0).all()
    assert crib_counts().min() == 6


def test_the_counts_account_for_every_four_card_crib():
    """Three splits per crib, each recorded in both orders."""
    assert crib_counts().sum() == 2 * len(SPLITS) * NUM_HOLDINGS


# --- values ---------------------------------------------------------------------------------------

def test_four_fives_is_the_best_crib_there_is():
    """
    Twelve for the pairs plus eight for the fifteens, and more when the starter is a ten-card.
    There is exactly one such crib, reachable only as `(5,5)` against `(5,5)`.
    """
    fives = fives_class()
    assert crib_ev().argmax() == fives * NUM_CLASSES + fives
    assert crib_ev()[fives, fives] == pytest.approx(22.667, abs=0.01)
    assert crib_counts()[fives, fives] == 2 * len(SPLITS)


def test_a_crib_is_always_worth_something():
    """Four cards and a starter cannot score nothing on average over all starters."""
    assert crib_ev().min() > 0


def test_the_mean_crib_is_the_familiar_figure():
    """Around five points, which is what the dealer's discard edge is built out of."""
    assert 4.5 < crib_ev().mean() < 5.5


def test_throwing_fives_beats_throwing_junk():
    """The single fact the dealer's whole discard strategy rests on."""
    fives = fives_class()
    junk = class_index(DECK[position(DECK[0])], DECK[position(DECK[38])])
    assert crib_ev()[fives].mean() > crib_ev()[junk].mean()


# --- the holdings the matrix was built from ----------------------------------------------------------

def test_the_holdings_are_indexed_by_their_own_rank():
    """
    Built by placing each combination at `holding_index`, not by a running counter — the ranking is
    colexicographic and `itertools.combinations` is not.
    """
    holdings = crib_holdings()
    assert holdings.shape == (NUM_HOLDINGS, 4)
    sample = np.array([0, 1, 12345, 270_724])
    assert np.array_equal(holding_index(holdings[sample].astype(np.int64)), sample)


def test_every_holding_is_four_distinct_cards():
    sample = crib_holdings()[::5000].astype(np.int64)
    assert (np.diff(np.sort(sample, axis=1), axis=1) > 0).all()

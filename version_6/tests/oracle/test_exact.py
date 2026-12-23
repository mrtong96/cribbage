"""
The exact oracle (M1, DESIGN.md §7.2, §7.3).

What makes these worth having is that each one can be checked **without trusting the oracle**: a
closed form for the flush, a starter count that must come out at `deck - kept`, a distribution a
reader can account for card by card, and the twenty-nine everybody already knows.

An oracle whose answers can only be confirmed by the thing it validates is not an oracle.
"""
import math

import pytest

from version_6.src.oracle import exact
from version_6.src.rules import cards
from version_6.src.rules.size import MINI, NARROW, STANDARD, TINY


@pytest.mark.parametrize('size', [TINY, MINI, NARROW, STANDARD])
@pytest.mark.parametrize('held', [2, 3, 4])
def test_the_enumerated_flush_rate_matches_the_closed_form(size, held):
    """Two derivations of one number, so a disagreement says one of them is wrong."""
    assert exact.flush_rate(size, held) == pytest.approx(
        exact.flush_rate_closed(size, held), abs=1e-12)


@pytest.mark.parametrize('size', [MINI, STANDARD])
def test_a_show_distribution_covers_every_starter_it_allows(size):
    keep = tuple(range(size.kept))
    got = exact.show_distribution(size, keep)
    assert sum(got.values()) == size.deck - size.kept


def test_the_perfect_hands_distribution_accounts_for_every_starter():
    """
    Three fives and a jack: every outcome is attributable, which is what makes this a reference.

    Fourteen from the hand alone, fifteen where the starter is another heart and nobs pays, twenty
    where it is a ten-value card, twenty-one where it is a ten-value heart, twenty-two where it is
    one of the other three jacks, and twenty-nine for the last five.
    """
    keep = cards.hand('5C 5D 5S JH', STANDARD)
    assert exact.show_distribution(STANDARD, keep) == {14: 24, 15: 8, 20: 9, 21: 3, 22: 3, 29: 1}
    assert exact.mean_show(STANDARD, keep) == pytest.approx(
        (14 * 24 + 15 * 8 + 20 * 9 + 21 * 3 + 22 * 3 + 29) / 48)


def test_every_holding_enumerates_the_right_number_of_them():
    for size in (TINY, MINI):
        for held in (1, 2, 3):
            assert len(exact.every_holding(size, held)) == math.comb(size.deck, held)


@pytest.mark.slow
def test_the_best_hand_in_cribbage_is_twenty_nine():
    """
    Exhaustive over every keep and every starter, and it finds the hand everybody already knows.

    This is the one constant in the project a reader can confirm from outside it.
    """
    got, (keep, starter) = exact.best_show(STANDARD)
    assert got == 29
    assert sorted(card // STANDARD.suits for card in keep) == [4, 4, 4, 10], 'three fives and a jack'
    assert starter // STANDARD.suits == 4, 'cut the fourth five'
    assert starter % STANDARD.suits == [c for c in keep if c // STANDARD.suits == 10][0] \
        % STANDARD.suits, 'and it matches the jack, so nobs pays'


def test_a_reduced_size_has_its_own_ceiling():
    """MINI has five ranks, so the twenty-nine is unreachable and the oracle says so."""
    got, _ = exact.best_show(MINI)
    assert 0 < got < 29


def test_the_most_in_one_hand_is_a_bound_not_an_observation():
    """It must exceed the best show, because a hand is more than one seat's show."""
    best, _ = exact.best_show(MINI)
    assert exact.most_in_one_hand(MINI) > best

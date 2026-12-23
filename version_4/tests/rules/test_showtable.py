"""
The show table (DESIGN.md §3.3, §6.3).

Two things need pinning. The **ranking** must be a bijection, because the build writes each holding
to its own rank and a collision would silently overwrite rows rather than fail. And `mean_show`
must agree with enumerating starters directly — that agreement is the whole justification for the
table existing, since the alternative was a closed form that restates the scoring rules.
"""
from itertools import combinations

import numpy as np
import pytest

from version_4.src.rules.cards import DECK, hand, position
from version_4.src.rules.scoring import score_show
from version_4.src.rules.showtable import (NUM_HOLDINGS, UNSEEN_FROM_FOUR, UNSEEN_FROM_SIX,
                                           holding_index, mean_heels, mean_show, tables)


def indices(cards):
    return np.array([[position(c) for c in cards]])


def brute(held, gone, is_crib=False):
    """Mean show score by enumerating every starter not in `gone`."""
    unseen = [card for card in DECK if card not in gone]
    return sum(score_show(held, card, is_crib).total for card in unseen) / len(unseen)


# --- the ranking ---------------------------------------------------------------------------------

def test_the_ranking_is_a_bijection():
    """
    A collision would overwrite a row during the build rather than raise, so this is the guard.
    """
    seen = np.zeros(NUM_HOLDINGS, dtype=bool)
    for combo in combinations(range(len(DECK)), 4):
        seen[int(holding_index(list(combo)))] = True
    assert seen.all()


def test_the_ranking_ignores_the_order_given():
    assert holding_index([9, 2, 40, 7]) == holding_index([2, 7, 9, 40])


def test_the_ranking_is_colexicographic_not_combinations_order():
    """
    Worth a test because the two orders agree at both ends and differ in between, so a build that
    used a running counter would look right on any spot check of the first or last row.
    """
    assert int(holding_index([0, 1, 2, 3])) == 0
    assert int(holding_index([48, 49, 50, 51])) == NUM_HOLDINGS - 1
    assert int(holding_index([0, 1, 2, 4])) == 1
    assert int(holding_index([0, 1, 2, 5])) != 2      # lexicographic would say 2


# --- agreement with the engine --------------------------------------------------------------------

@pytest.mark.parametrize('held,gone', [
    (hand('5H 5S 5C JD'), hand('5H 5S 5C JD 2H 9S')),
    (hand('2H 5H 9H KH'), hand('2H 5H 9H KH 3S 7C')),
    (hand('2H 7S 9C KD'), hand('2H 7S 9C KD 4H 8S')),
    (hand('JH JS 4C 6D'), hand('JH JS 4C 6D 2H 8C')),
    (hand('AH 2H 3H 4H'), hand('AH 2H 3H 4H 5H 6H')),
])
def test_mean_show_matches_enumeration(held, gone):
    for is_crib in (False, True):
        assert mean_show(indices(held), indices(gone), is_crib=is_crib)[0] == pytest.approx(
            brute(held, gone, is_crib))


def test_the_crib_scores_no_four_card_flush():
    """
    §3.7's quietest rule, and the reason this module tabulates rather than derives.

    Four hearts are worth four in hand and nothing in the crib, so the two variants must differ by
    about that much on a flush holding — and not at all on one without.
    """
    held, gone = hand('2H 5H 9H KH'), hand('2H 5H 9H KH 3S 7C')
    in_hand = mean_show(indices(held), indices(gone))[0]
    in_crib = mean_show(indices(held), indices(gone), is_crib=True)[0]
    assert in_hand - in_crib == pytest.approx(3.2, abs=0.1)

    mixed = hand('2H 5S 9C KD')
    gone_mixed = hand('2H 5S 9C KD 3S 7C')
    assert (mean_show(indices(mixed), indices(gone_mixed))[0]
            == mean_show(indices(mixed), indices(gone_mixed), is_crib=True)[0])


def test_the_best_and_worst_cells_are_the_known_ones():
    hand_table, crib_table = tables()
    assert hand_table.max() == 29 and crib_table.max() == 29
    assert hand_table.min() == 0 and crib_table.min() == 0


def test_a_holding_never_scores_against_itself():
    """Cells where the starter is one of the four held cards are unreachable and left at zero."""
    hand_table = tables()[0]
    held = hand('5H 5S 5C JD')
    row = hand_table[holding_index(indices(held))][0]
    assert all(row[position(card)] == 0 for card in held)


# --- the blocker correction -----------------------------------------------------------------------

def test_the_discarded_cards_change_the_average():
    """
    §6.3's correction. A keep averaged over 48 starters is a different number from the same keep
    averaged over the 46 that remain once its owner's two discards are also known to be gone — and
    v3 had to patch this in after the fact.
    """
    held = hand('5H 5S 5C JD')
    over_46 = mean_show(indices(held), indices(hand('5H 5S 5C JD 5D TH')))[0]
    over_48 = mean_show(indices(held), indices(held))[0]
    assert over_46 != pytest.approx(over_48)


def test_discarding_the_last_five_costs_the_hand():
    """Throwing the fourth five removes the starter that makes this holding twenty-nine."""
    held = hand('5H 5S 5C JD')
    keeping = mean_show(indices(held), indices(hand('5H 5S 5C JD 2H 9S')))[0]
    throwing = mean_show(indices(held), indices(hand('5H 5S 5C JD 5D 9S')))[0]
    assert throwing < keeping


def test_the_unseen_counts_are_the_ones_the_rules_imply():
    assert UNSEEN_FROM_SIX == 46
    assert UNSEEN_FROM_FOUR == 48


# --- heels ------------------------------------------------------------------------------------------

def test_heels_is_blocked_by_the_jacks_you_hold():
    """A hand full of jacks has made its own heels less likely, and stage 1 has to see that."""
    assert mean_heels(0) > mean_heels(1) > mean_heels(4)
    assert mean_heels(4) == 0.0
    assert mean_heels(0) == pytest.approx(2 * 4 / 46)

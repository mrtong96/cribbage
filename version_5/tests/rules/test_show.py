"""
The show (DESIGN.md §3.3).

Hand-worked cases at full size, per M0's acceptance. These are the rules that fail *quietly* --
§3.7 lists the crib flush, nobs and multiplicity by name -- so the cases are chosen to separate
rules that are easy to conflate rather than to cover the space.

The 29-hand is here because it is the one total every cribbage implementation should be able to
produce, and it exercises fifteens, a quad and nobs at once.
"""
import random

import pytest

from version_5.src.rules import show
from version_5.src.rules.cards import hand, parse
from version_5.src.rules.size import MINI, STANDARD, Size


def counted(text, starter, is_crib=False, size=STANDARD):
    return show.score(hand(text, size), parse(starter, size), size, is_crib)


# --- the totals everyone knows ---------------------------------------------------------------

def test_the_twenty_nine_hand():
    """Four fives and a jack, cut the five of the jack's suit: 16 fifteens, 12 for the quad, 1 nobs."""
    assert counted('5H 5S 5C JD', '5D') == 29


def test_the_worst_hand_scores_nothing():
    """No fifteen, no pair, no run, no flush, no nobs -- and it has to come out zero, not one."""
    assert counted('AS 2H 3D 4C', '6H') != 0, 'A-2-3-4 is a run, so this is a control'
    assert counted('AS 3H 7D 9C', 'KH') == 0


def test_a_zero_hand_is_possible_which_is_what_makes_a_one_point_hand_possible():
    """§3.4's structural minimum rests on this: both hands and the crib can score nothing."""
    assert counted('AS 3H 7D 9C', 'KH') == 0


# --- the pieces, separated -------------------------------------------------------------------

def test_fifteens_count_every_subset_not_every_pair():
    """Two fives and a five-valued card make more fifteens than a pairwise scan would find."""
    assert show.fifteens([4, 4, 9], STANDARD) == 4      # 5+10, 5+10
    assert show.fifteens([4, 4, 4, 9], STANDARD) == 8   # three 5+10, and 5+5+5
    assert show.fifteens([6, 6, 0], STANDARD) == 2      # 7+7+1


def test_a_triple_is_six_and_a_quad_is_twelve_because_pairs_are_counted():
    assert show.pairs([4, 4]) == 2
    assert show.pairs([4, 4, 4]) == 6
    assert show.pairs([4, 4, 4, 4]) == 12


def test_the_longest_run_scores_and_the_shorter_ones_inside_it_do_not():
    assert show.runs([0, 1, 2]) == 3
    assert show.runs([0, 1, 2, 3]) == 4, 'four, not four plus two threes'


def test_a_double_run_counts_with_multiplicity():
    """
    The duplicated rank forms two distinct runs and both score. These are the *run* points only --
    A-2-3-3 is eight in total, but two of those are the pair, and keeping the pieces separate is
    what stops a scorer double-counting one of them.
    """
    assert show.runs([0, 1, 2, 2]) == 6, 'two runs of three'
    assert show.runs([0, 1, 2, 2, 2]) == 9, 'three runs of three'
    assert show.runs([0, 0, 1, 2, 2]) == 12, 'four runs of three'


def test_an_intervening_gap_breaks_a_run():
    assert show.runs([0, 1, 3, 4]) == 0


def test_runs_do_not_wrap():
    """Ace is low, so `Q-K-A` is not a run -- and it needs no code, because ranks are indices."""
    assert show.runs([11, 12, 0]) == 0


# --- the two suit rules ----------------------------------------------------------------------

def test_a_hand_flush_is_four_and_five_with_the_starter():
    # chosen to score nothing else: no fifteen, pair, run or nobs, so the total is the flush
    assert counted('3H 4H 9H KH', '7S') == 4
    assert counted('3H 4H 9H KH', '7H') == 5


def test_a_crib_flush_is_five_only():
    """
    §3.3's one asymmetry and the rule most often implemented wrong: four crib cards of a suit are
    worth nothing unless the starter joins them.
    """
    assert counted('3H 4H 9H KH', '7S', is_crib=True) == 0
    assert counted('3H 4H 9H KH', '7H', is_crib=True) == 5


def test_the_crib_flag_changes_the_flush_and_nothing_else():
    """Everything else about a crib is identical to a hand -- which is why there is one scorer."""
    for text, starter in [('5H 5S 5C JD', '5D'), ('AS 3H 7D 9C', 'KH'), ('AS 2H 3D 4C', '6H')]:
        as_hand = show.breakdown(hand(text), parse(starter), STANDARD, is_crib=False)
        as_crib = show.breakdown(hand(text), parse(starter), STANDARD, is_crib=True)
        assert {k: v for k, v in as_hand.items() if k != 'flush'} == \
               {k: v for k, v in as_crib.items() if k != 'flush'}


def test_nobs_is_the_jack_of_the_starters_suit():
    assert counted('JH 2S 5D 9C', '7H') == 2 + 1, 'the fifteen J+5, and nobs'
    assert show.nobs(hand('JH 2S 5D 9C'), parse('7S'), STANDARD) == 0, 'wrong suit'
    assert show.nobs(hand('JH 2S 5D 9C'), parse('7H'), STANDARD) == 1


def test_nobs_is_not_heels():
    """
    His heels is the dealer's two for *turning* a jack, at §5.3's event 2, and it is not scored at
    the show. Conflating them is how version_4 put heels in the wrong place in the sequence (§5.6).
    """
    starter = parse('JH')
    assert show.nobs(hand('2S 5D 9C 3H'), starter, STANDARD) == 0, 'a jack starter is not nobs'


def test_a_deck_with_no_jack_scores_no_nobs():
    assert show.nobs(hand('AH 3C 5D 2S', MINI), parse('4H', MINI), MINI) == 0


# --- the same code at a smaller size ----------------------------------------------------------

def test_the_mini_game_scores_with_the_same_scorer():
    """§7.2's whole point: not a second implementation, the same one at a smaller setting."""
    got = show.score(hand('AH 2H 3H 4H', MINI), parse('5H', MINI), MINI)
    assert got == 5 + 5 + 2, 'a five-card run, a five-card flush, and 1+2+3+4+5'


def test_a_size_with_a_different_scoring_count_scores_differently():
    """
    `fifteen` is a parameter, so a game that scores at sixteen scores at sixteen. Worth asserting
    because the alternative is a constant nobody notices until the mini game needs a different one.
    """
    sixteen = Size(fifteen=16)
    assert show.fifteens([6, 6, 0], sixteen) == 0
    assert show.fifteens([6, 6, 1], sixteen) == 2


# --- the itemisation -------------------------------------------------------------------------

@pytest.mark.parametrize('text, starter, is_crib', [
    ('5H 5S 5C JD', '5D', False),
    ('2H 5H 9H KH', '7H', True),
    ('AS 2H 3D 4C', '6H', False),
    ('JH 2S 5D 9C', '7H', False),
])
def test_the_breakdown_sums_to_the_score(text, starter, is_crib):
    """
    Arithmetic rather than agreement: `breakdown` calls the same functions `score` does, so this
    checks the sum and not whether two scorers concur. Two scorers is what §6.5 forbids.
    """
    parts = show.breakdown(hand(text), parse(starter), STANDARD, is_crib)
    assert sum(parts.values()) == show.score(hand(text), parse(starter), STANDARD, is_crib)


def test_the_score_does_not_depend_on_the_order_the_cards_are_given_in():
    """A holding is a set. Order-dependence here would be a bug the play phase would then inherit."""
    cards = list(hand('5H 5S 5C JD'))
    starter = parse('5D')
    want = show.score(cards, starter, STANDARD)
    for _ in range(20):
        random.shuffle(cards)
        assert show.score(cards, starter, STANDARD) == want

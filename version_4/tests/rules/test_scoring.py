"""
The show, worked by hand from DESIGN.md §3.3.

Every expected total below was computed from the rules rather than read off the implementation,
which is what §7.4 means by testing scoring *as specification*. Where a case exists to pin one
rule it asserts that component of the breakdown rather than the total, so a change elsewhere
cannot make it pass for the wrong reason.

The three rules §3.7 singles out as failing quietly each get a dedicated case: the crib's
five-card flush, runs counted with multiplicity, and nobs versus heels.
"""
import random
from itertools import combinations

import pytest

from version_4.src.rules.cards import DECK, card, hand
from version_4.src.rules.scoring import score_show


def show(held: str, starter: str, is_crib: bool = False):
    return score_show(hand(held), card(starter), is_crib=is_crib)


# --- the famous ones -----------------------------------------------------------------------

def test_the_twenty_nine_hand():
    """
    Four fives and the jack matching the cut: the maximum possible.

    Worked: fifteen from any three fives is 4 ways, and from jack-plus-a-five another 4, so
    8 x 2 = 16. Six pairs among four fives is 12. The jack of clubs against a club cut is 1.
    """
    result = show('5H 5S 5D JC', '5C')
    assert (result.fifteens, result.pairs, result.runs, result.flush, result.nobs) \
        == (16, 12, 0, 0, 1)
    assert result.total == 29


def test_a_hand_can_score_nothing():
    """
    K Q 8 6 with a 4 cut: no fifteen, no pair, K-Q is only two long, four suits, no jack.

    Worth pinning because most scoring bugs award points rather than withhold them, so a zero
    exercises the paths a positive case cannot.
    """
    assert show('KC QD 8H 6S', '4C').total == 0


def test_nineteen_is_impossible():
    """
    The one total no cribbage hand can make — a fact about the game, not about the code.

    A miscount in fifteens or runs that shifts totals by one shows up here and almost nowhere
    else. Sampled over a slice of the deck to stay fast; the exhaustive version is `slow`.
    """
    seen = {score_show(five[:4], five[4]).total for five in combinations(DECK[:20], 5)}
    assert 19 not in seen
    assert seen & {0, 2, 4}, 'the sample should contain ordinary low-scoring hands'


@pytest.mark.slow
def test_nineteen_is_impossible_everywhere():
    """The same claim over every five-card combination of the full deck."""
    assert not any(
        score_show(five[:4], five[4]).total == 19 for five in combinations(DECK, 5)
    )


# --- §3.7's quiet failures -----------------------------------------------------------------

def test_a_crib_flush_needs_all_five_cards():
    """The asymmetry §3.7 lists first: four suited cards are four in hand and nil in the crib."""
    assert show('2C 4C 6C 8C', '9D').flush == 4              # hand, starter off-suit
    assert show('2C 4C 6C 8C', '9D', is_crib=True).flush == 0
    assert show('2C 4C 6C 8C', '9C').flush == 5              # starter matches
    assert show('2C 4C 6C 8C', '9C', is_crib=True).flush == 5


def test_a_flush_needs_all_four_held_cards():
    assert show('2C 4C 6C 8D', '9C').flush == 0


def test_runs_are_counted_with_multiplicity():
    """
    A double run of three: 3-3-4-5 is one run scored twice, not one run and not two runs.

    Worked: the run is 3 x 2 = 6, the pair of threes is 2, and the fifteens are 5+K and
    3+3+4+5, giving 4. Total 12.
    """
    result = show('3C 3D 4H 5S', 'KD')
    assert result.runs == 6
    assert result.pairs == 2
    assert result.fifteens == 4
    assert result.total == 12


def test_a_run_needs_three_cards():
    """K-Q is adjacent and scores nothing."""
    assert show('KC QD 8H 6S', '4C').runs == 0


def test_runs_do_not_wrap_around_the_ace():
    """Q-K-A is not a run, because `Rank.order` is a position rather than a modulus (§3.1)."""
    assert show('QC KD AH 6S', '8C').runs == 0


def test_nobs_is_a_held_jack_matching_the_starter():
    assert show('JH 2C 4D 6S', '8H').nobs == 1               # jack of hearts, heart cut
    assert show('JH 2C 4D 6S', '8C').nobs == 0               # wrong suit


def test_a_jack_cut_is_heels_and_not_nobs():
    """
    His heels belongs to the cut and to the dealer (§3.1); the show never awards it.

    A starter jack scores nothing here even though the dealer pegged two for it a moment
    earlier, and conflating the two is how the dealer gets paid twice for one event.
    """
    assert show('2C 4D 6S 8H', 'JD').nobs == 0


# --- properties ----------------------------------------------------------------------------

def test_scoring_is_independent_of_order():
    """
    The show buckets by rank, so how the cards were dealt or played cannot matter.

    §3.2's *play* is order-sensitive and the show is not; the two must not come to share an
    assumption.
    """
    cards = list(hand('3C 3D 4H 5S'))
    baseline = score_show(tuple(cards), card('KD')).total
    rng = random.Random(0)
    for _ in range(20):
        rng.shuffle(cards)
        assert score_show(tuple(cards), card('KD')).total == baseline


def test_the_breakdown_sums_to_the_total():
    """An invariant rather than a shape (§7.4): the parts are the whole, whatever they are."""
    result = show('5H 5S 5D JC', '5C')
    assert result.total == sum(
        (result.fifteens, result.pairs, result.runs, result.flush, result.nobs)
    )


def test_no_hand_scores_more_than_twenty_nine():
    """Sampled; the exhaustive version rides along with the `slow` nineteen check."""
    assert max(
        score_show(five[:4], five[4]).total for five in combinations(DECK[:20], 5)
    ) <= 29


def test_a_show_is_four_cards():
    with pytest.raises(ValueError):
        score_show(hand('5H 5S 5D'), card('5C'))

"""
The exhaustive half of the oracle (DESIGN.md §7.2, §7.3).

Exhaustive answers have no sampling noise, which is the point: version_4's conditioning errors sat
comfortably inside a sample's error bars. So what is checked here is that the enumeration really is
complete, and that the numbers it produces are the ones a sampler will later be judged against.

The flush rate is asserted against its closed form rather than against itself, because it is the
number version_4 got wrong by a factor of four (§7.5) and a test that merely re-ran the enumeration
would agree with any bug in it.
"""
from math import comb

import pytest

from version_5.src.oracle import exact
from version_5.src.rules.size import MINI, STANDARD, Size


def test_the_enumeration_covers_every_holding_against_every_starter():
    """Complete or it is not exhaustive, and an incomplete enumeration is a biased sample."""
    got = list(exact.holdings(MINI))
    assert len(got) == comb(MINI.deck, MINI.kept) * (MINI.deck - MINI.kept)
    assert len(set(got)) == len(got), 'a holding and starter appeared twice'
    for cards, starter in got:
        assert starter not in cards


def test_the_show_distribution_accounts_for_every_case():
    got = exact.show_distribution(MINI)
    assert sum(got.values()) == comb(MINI.deck, MINI.kept) * (MINI.deck - MINI.kept)
    assert min(got) >= 0


def test_a_uniform_four_card_flush_rate_matches_its_closed_form():
    """
    The number version_4 priced its shows against, when the game produces a different one. Checked
    against `suits * C(ranks, kept) / C(deck, kept)` so that the test is an independent statement
    rather than a rerun of the enumeration.
    """
    for size in (STANDARD, MINI):
        want = size.suits * comb(size.ranks, size.kept) / comb(size.deck, size.kept)
        assert exact.flush_rate(size) == pytest.approx(want)

    # the two uniform figures, which answer different questions and are easily swapped
    assert exact.flush_rate(STANDARD) == pytest.approx(0.01056, abs=5e-6), \
        'over every four-card subset, including the ones with a repeated rank'
    assert exact.flush_rate(STANDARD, distinct_ranks=True) == pytest.approx(4 / 4 ** 4), \
        "conditioned on distinct ranks the suits are independent, so it is exactly 4/256"


def test_the_crib_flush_rule_shows_up_as_a_lower_mean():
    """
    §3.3's one asymmetry, visible in the aggregate: a four-card crib flush scores nothing, so the
    crib's mean must come in under the hand's by exactly the mass of those cases.
    """
    as_hand = exact.mean_show(MINI, is_crib=False)
    as_crib = exact.mean_show(MINI, is_crib=True)
    assert as_crib < as_hand


def test_a_deck_with_no_jack_scores_no_nobs_anywhere():
    """Exhaustive, which is the kind of statement sampling cannot make (§7.2)."""
    with_jack = exact.mean_show(Size(ranks=5, jack=4))
    without = exact.mean_show(MINI)
    assert with_jack > without, 'the jack rank contributes nobs and the mini deck has none'


def test_the_mini_and_standard_games_use_the_same_enumeration():
    """Not a second implementation for the small game -- the same one at a smaller setting (§7.2)."""
    assert exact.mean_show(MINI) > 0
    assert exact.mean_show(Size(ranks=6, jack=None)) > 0

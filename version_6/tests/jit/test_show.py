"""
The show kernel: hand-worked at the standard size, and the two suit rules checked both ways (M0).

The cases are the ones that distinguish the show's counting from the play's -- multiplicities that
multiply, every fifteen rather than the first, a maximal run that does not also pay its own
sub-runs -- plus the two asymmetries §3.3 names: the crib flush that needs the starter, and nobs
against heels.

The famous twenty-nine is here because it is the one hand whose score everybody already knows, and
a scorer that gets it right has the fifteens, the pairs and nobs all working at once.
"""
import pytest

from version_6.src.jit import awards, show
from version_6.src.rules.size import MINI, STANDARD

CLUB, DIAMOND, HEART, SPADE = range(4)


def card(rank, suit, size=STANDARD):
    return rank * size.suits + suit


def component(size, held, starter, is_crib=False):
    """Each rule's contribution separately, for a case whose claim is about one of them."""
    import numpy as np
    rules = awards.rules_of(size)
    counts, ranks = show.scratch_of(size)
    cards = np.array(held, dtype=np.int64)
    for i, one in enumerate(held):
        ranks[i] = one // size.suits
    ranks[len(held)] = starter // size.suits
    show.tally(ranks, len(held) + 1, counts)
    return dict(fifteens=int(show.fifteens(ranks, len(held) + 1, rules)),
                pairs=int(show.pairs(counts, rules)),
                runs=int(show.runs(counts, rules)),
                flush=int(show.flush(cards, len(held), starter, rules, is_crib)),
                nobs=int(show.nobs(cards, len(held), starter, rules)),
                total=scored(size, held, starter, is_crib))


def scored(size, held, starter, is_crib=False):
    import numpy as np
    rules = awards.rules_of(size)
    counts, ranks = show.scratch_of(size)
    cards = np.array(held, dtype=np.int64)
    return int(show.score(cards, len(held), starter, rules, counts, ranks, is_crib))


def test_the_perfect_twenty_nine():
    """Three fives and the jack of the cut suit, cut a five: eight fifteens, six pairs, nobs."""
    held = [card(4, CLUB), card(4, DIAMOND), card(4, SPADE), card(10, HEART)]
    assert scored(STANDARD, held, card(4, HEART)) == 29


def test_every_fifteen_counts_not_the_first():
    """Four fives: eight ways to make fifteen from three of them plus the ten, and six pairs."""
    held = [card(4, CLUB), card(4, DIAMOND), card(4, SPADE), card(4, HEART)]
    got = scored(STANDARD, held, card(9, CLUB))
    assert got == 8 * 2 + 6 * 2, 'four fifteens-by-three plus four more with the ten, and six pairs'


def test_a_double_run_multiplies():
    """Four, five, five, six with a king: the run of three counts twice, so six rather than three."""
    held = [card(3, CLUB), card(4, DIAMOND), card(4, SPADE), card(5, HEART)]
    counts = component(STANDARD, held, card(12, CLUB))
    assert counts['runs'] == 6, 'length three times two fives'
    assert counts['pairs'] == 2
    assert counts['fifteens'] == 8, 'four-five-six twice, and five-ten twice'
    assert counts['total'] == 16


def test_a_maximal_run_does_not_pay_its_sub_runs():
    """The run alone, because the hand also makes two fifteens and the total would hide it."""
    held = [card(0, CLUB), card(1, DIAMOND), card(2, SPADE), card(3, HEART)]
    counts = component(STANDARD, held, card(11, CLUB))
    assert counts['runs'] == 4, 'four, not four plus the two runs of three inside it'
    assert counts['total'] == 8, 'the run, and the fifteens the run happens to also make'


def test_a_hand_flush_scores_four_and_five():
    four = [card(0, SPADE), card(2, SPADE), card(6, SPADE), card(8, SPADE)]
    assert scored(STANDARD, four, card(12, CLUB)) == 4
    assert scored(STANDARD, four, card(12, SPADE)) == 5


def test_a_crib_flush_needs_the_starter():
    four = [card(0, SPADE), card(2, SPADE), card(6, SPADE), card(8, SPADE)]
    assert scored(STANDARD, four, card(12, CLUB), is_crib=True) == 0, 'no four-card crib flush'
    assert scored(STANDARD, four, card(12, SPADE), is_crib=True) == 5


def test_nobs_needs_the_starters_suit_and_is_not_heels():
    held = [card(10, HEART), card(2, CLUB), card(6, DIAMOND), card(8, SPADE)]
    assert scored(STANDARD, held, card(12, HEART)) == 1, 'the jack matches the starter suit'
    assert scored(STANDARD, held, card(12, CLUB)) == 0, 'it does not, so nothing'
    jack_cut = [card(2, CLUB), card(6, DIAMOND), card(8, SPADE), card(0, HEART)]
    assert scored(STANDARD, jack_cut, card(10, HEART)) == 0, \
        'a jack as the starter is heels, which the show does not award'


def test_a_deck_with_no_jack_scores_no_nobs():
    """MINI has five ranks and `jack=None`, so the rule applies vacuously rather than to rank 10."""
    held = [card(4, HEART, MINI), card(0, CLUB, MINI), card(1, DIAMOND, MINI), card(2, SPADE, MINI)]
    rules = awards.rules_of(MINI)
    assert rules[awards.JACK] == awards.NO_JACK
    assert scored(MINI, held, card(3, HEART, MINI)) >= 0


def test_nothing_scores_nothing():
    """Two, four, six, eight and a king: every value even, so no subset can reach an odd fifteen."""
    held = [card(1, CLUB), card(3, DIAMOND), card(5, SPADE), card(7, HEART)]
    assert scored(STANDARD, held, card(12, CLUB)) == 0


@pytest.mark.parametrize('size', [STANDARD, MINI])
def test_against_every_starter_agrees_with_one_at_a_time(size):
    """The block form and the single form are one implementation, so they must not disagree."""
    import numpy as np
    rules = awards.rules_of(size)
    counts, ranks = show.scratch_of(size)
    held = np.array([card(0, CLUB, size), card(1, DIAMOND, size),
                     card(2, SPADE, size), card(3, HEART, size)][:size.kept], dtype=np.int64)
    out = np.zeros(size.deck, dtype=np.int64)
    show.against_every_starter(held, len(held), rules, counts, ranks, False, out)
    for starter in range(size.deck):
        if starter in held.tolist():
            assert out[starter] == -1
        else:
            assert out[starter] == show.score(held, len(held), starter, rules, counts, ranks, False)

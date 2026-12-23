"""
The play (DESIGN.md §3.2), driven through the readable wrapper.

§3.7 names three failures here that are silent when wrong, and each has its own case: the limit
paying two *instead of* the go, the reset handing the lead to the seat that did **not** lay last,
and runs read order-insensitively over the last `k`.

Awards are asserted **in order**, not as a total. §5.6's leaf has to know who crossed first, so a
play phase that got the total right and the order wrong would satisfy a sum and break the endgame --
which is what happened to version_4's heels (§5.4).

The fixtures alternate deliberately: cards are laid pone, dealer, pone, dealer, so each hand holds
the cards that seat actually plays. Getting that wrong raises rather than mis-scoring, which is the
wrapper earning its keep.
"""
import pytest

from version_5.src.rules.cards import hand, parse
from version_5.src.rules.play import Play
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import STANDARD


def playing(pone, dealer, size=STANDARD):
    return Play(hand(pone, size), hand(dealer, size), size)


def run(game, order):
    """Lay the named cards in order, collecting every award as it happens."""
    got = []
    for text in order.split():
        got.extend(game.lay(parse(text, game.size)))
    return got


def shape(awards):
    return [(a.seat, a.points, a.reason) for a in awards]


# --- who leads, and the shape of a series ------------------------------------------------------

def test_the_pone_leads():
    """§3.2, and the first place a seat/role confusion would show (§13.1)."""
    assert playing('5H 6S 7D 8C', 'AH 2S 3D 4C').turn is Seat.PONE


def test_a_lay_alternates_the_turn():
    game = playing('5H 6S 7D 8C', 'AH 2S 3D 4C')
    game.lay(parse('5H'))
    assert game.turn is Seat.DEALER
    game.lay(parse('AH'))
    assert game.turn is Seat.PONE


def test_the_count_accumulates_by_value_not_by_rank():
    """§3.1's two meanings: a king adds ten and is still a different rank from a queen."""
    game = playing('KH QS 2D 3C', 'AH 4S 5D 6C')
    game.lay(parse('KH'))
    assert game.total == 10


def test_a_card_the_seat_does_not_hold_is_refused():
    game = playing('5H 6S 7D 8C', 'AH 2S 3D 4C')
    with pytest.raises(ValueError, match='does not hold'):
        game.lay(parse('AH'))


# --- scoring during a series -------------------------------------------------------------------

def test_a_fifteen_scores_two():
    game = playing('7H 2S 3D 4C', '8H 5S 6D 9C')
    assert shape(run(game, '7H 8H')) == [(Seat.DEALER, 2, 'fifteen')]


def test_pairs_score_two_six_and_twelve():
    """Sevens rather than fives, so no fifteen lands in the middle of the sequence."""
    game = playing('7H 7S 2D 3C', '7D 7C 9H TS')
    got = run(game, '7H 7D 7S 7C')
    assert [(a.points, a.reason) for a in got] == [(2, 'pair'), (6, 'pair'), (12, 'pair')]


def test_a_run_scores_its_length_regardless_of_the_order_played():
    """§3.7's third quiet failure: the last `k` need only *be* consecutive, not arrive in order."""
    game = playing('5H 6H 2D AC', '7S 9D TC 8S')
    assert shape(run(game, '5H 7S 6H')) == [(Seat.PONE, 3, 'run')]


def test_the_longest_run_wins_and_grows_as_it_extends():
    game = playing('5H 7S 2D AC', '6H 8S 9D TC')
    got = run(game, '5H 6H 7S')
    assert shape(got) == [(Seat.PONE, 3, 'run')]
    assert shape(game.lay(parse('8S'))) == [(Seat.DEALER, 4, 'run')]


def test_an_intervening_card_breaks_the_run():
    game = playing('5H 7H 2D AC', '6S QD 3H 4C')
    run(game, '5H 6S 7H')
    got = game.lay(parse('QD'))
    assert not [a for a in got if a.reason == 'run'], 'a queen does not extend 5-6-7'


def test_runs_do_not_wrap():
    """Ace is low, so `Q-K-A` is not a run -- and it needs no code, because these are indices."""
    game = playing('QH AH 2D 3C', 'KS 4H 5D 6C')
    got = run(game, 'QH KS AH')
    assert not [a for a in got if a.reason == 'run']


# --- the go, the limit, and the reset -----------------------------------------------------------

def test_the_limit_pays_two_instead_of_the_go():
    """
    §3.7's second quiet failure and the commonest way to over-award. Exactly one award closes a
    series, and reaching the limit *is* that award rather than an extra one beside it.
    """
    game = playing('KH QS 2D 3C', 'KD AH 4H 5C')
    got = run(game, 'KH KD QS')                      # 10, 20, 30
    assert not [a for a in got if a.reason in ('limit', 'go')]
    got = game.lay(parse('AH'))                      # 31
    assert shape(got) == [(Seat.DEALER, 2, 'limit')]
    assert not [a for a in got if a.reason == 'go'], 'the limit replaces the go, never joins it'


def test_the_go_pays_one_to_whoever_laid_last():
    """At thirty, with nothing under two in either hand, the series closes on the lay that made it."""
    game = playing('KH QS 4D 5C', 'KD JS 6H 7C')
    got = run(game, 'KH KD QS')                      # 10, 20, 30 -- nobody can follow
    closing = [a for a in got if a.reason == 'go']
    assert shape(closing) == [(Seat.PONE, 1, 'go')]


def test_after_a_reset_the_lead_goes_to_whoever_did_not_lay_last():
    """
    §3.7's second failure, other half. Getting it backwards hands the lead to the wrong seat for the
    rest of the hand -- a strategic difference no total-points check would catch.
    """
    game = playing('KH QS 4D 5C', 'KD JS 6H 7C')
    run(game, 'KH KD QS')                            # the pone laid last
    assert game.turn is Seat.DEALER, 'the pone laid last, so the dealer leads'
    assert game.last is None, 'a reset clears who laid last'
    assert game.total == 0
    assert game.laid == (), 'and the series, so pairs and runs start again'


def test_scoring_restarts_after_a_reset():
    """Pairs and runs count only within the current series, so the history is gone."""
    game = playing('KH QS 4D 5C', 'KD JS 6H 7C')
    run(game, 'KH KD QS')
    got = game.lay(parse('JS'))                      # a jack onto an empty count
    assert not [a for a in got if a.reason == 'pair'], 'the kings are in the previous series'
    assert game.total == 10


def test_a_seat_that_cannot_play_is_skipped_rather_than_submitting_a_go():
    """
    The go lives in the turn order, so no policy has to submit it -- and none can forget to. Here
    the dealer is stuck at twenty-three and the pone carries on alone.
    """
    game = playing('KH 3C QS JD', 'AH 2S 9D TC')
    run(game, 'KH AH QS 2S')                         # 10, 11, 21, 23
    assert game.turn is Seat.PONE
    with pytest.raises(ValueError, match='cannot lay'):
        game.lay(parse('JD'))                        # would make thirty-three
    # twenty-six, and now neither seat can follow, so the pone takes the go for its own last card
    assert shape(game.lay(parse('3C'))) == [(Seat.PONE, 1, 'go')]

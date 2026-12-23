"""
One hand, and the order its awards arrive in (DESIGN.md §3.4, §5.3).

The point of these is **order**, not totals. §5.6's leaf has to know who crossed first when both
would cross, so a hand that got the sum right and the sequence wrong would satisfy every
points-based check and break the endgame -- which is exactly what happened to version_4's heels.

So the cases here are mostly about what happens *at* the target: heels landing before a card is
laid, the pone counting out before the dealer counts a bigger hand, and the crib arriving last.
"""
import pytest

from version_5.src.rules import hand as hands
from version_5.src.rules.cards import hand, parse
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import STANDARD, Size


def throw_last_two(state):
    return state.held[-2:]


def lay_first_legal(view):
    return view.legal[0]


def dealt(pone, dealer, starter):
    return hands.Deal(hand(pone), hand(dealer), parse(starter))


def run(deal, pone=0, dealer=0, size=STANDARD, discard=throw_last_two, choose=lay_first_legal):
    return hands.play(deal, {Seat.PONE: pone, Seat.DEALER: dealer}, size, discard, choose)


# --- the shape of a finished hand --------------------------------------------------------------

def test_a_hand_plays_out_and_leaves_the_board_where_the_awards_put_it():
    got = run(dealt('5H 6S 7D 8C 2H 3S', 'AH 4S 9D TC JS QD', 'KH'))
    assert got.winner is None
    for seat in (Seat.PONE, Seat.DEALER):
        taken = sum(a.points for a in got.awards if a.seat is seat)
        assert got.scores[seat] == taken


def test_the_discard_goes_to_the_crib_and_the_keeps_are_what_is_left():
    got = run(dealt('5H 6S 7D 8C 2H 3S', 'AH 4S 9D TC JS QD', 'KH'))
    assert got.crib == hand('2H 3S') + hand('JS QD')
    assert got.kept[Seat.PONE] == hand('5H 6S 7D 8C')
    assert len(got.kept[Seat.DEALER]) == 4


def test_an_illegal_discard_is_refused_before_anything_scores():
    with pytest.raises(ValueError, match='does not hold'):
        run(dealt('5H 6S 7D 8C 2H 3S', 'AH 4S 9D TC JS QD', 'KH'),
            discard=lambda state: hand('KS KD'))


def test_a_starter_that_is_also_in_a_hand_is_refused():
    with pytest.raises(ValueError, match='starter is also'):
        run(dealt('5H 6S 7D 8C 2H 3S', 'AH 4S 9D TC JS QD', '5H'))


# --- the order, which is the whole point -------------------------------------------------------

def test_heels_arrives_before_any_card_is_laid():
    """
    §5.4: heels is event 2, before the play. version_4 folded it into the boundary -- exact for the
    total, wrong for the order -- and read 0.4109 at (120, 120) where the engine plays 0.3871.
    """
    got = run(dealt('5H 6S 7D 8C 2H 3S', 'AH 4S 9D TC QS QD', 'JH'))
    assert got.awards[0] == hands.Award(Seat.DEALER, 2, 'heels')


#: four fives against four jacks on a ten. Every count is nonzero -- 28, 13 and 5 -- and nothing
#: crosses from nil, so the whole sequence is visible at once.
COUNTED = ('5H 5S 5C 5D 2H 3S', 'JH JS JC JD 9H 8S', 'TD')


def test_the_counts_come_last_and_in_the_order_pone_dealer_crib():
    got = run(dealt(*COUNTED))
    counts = [a for a in got.awards if a.reason in ('show', 'crib')]
    assert [(a.seat, a.points, a.reason) for a in counts] == [
        (Seat.PONE, 28, 'show'), (Seat.DEALER, 13, 'show'), (Seat.DEALER, 5, 'crib')]
    assert got.awards[-3:] == tuple(counts), 'the counts are the last thing that happens'


def test_no_award_is_recorded_after_the_game_ends():
    """§3.4: play stops the instant either score reaches the target, mid-count included."""
    got = run(dealt('5H 6S 7D 8C 2H 3S', 'AH 4S 9D TC JS QD', 'KH'), pone=120)
    assert got.over
    assert got.awards[-1].seat is got.winner
    assert got.scores[got.winner] >= STANDARD.target
    assert sum(a.points for a in got.awards if a.seat is got.winner) + 120 == got.scores[Seat.PONE]


def test_heels_alone_can_end_a_game_before_the_play():
    """The earliest a hand can end, and the case that makes heels' position load-bearing."""
    got = run(dealt('5H 6S 7D 8C 2H 3S', 'AH 4S 9D TC QS QD', 'JH'), dealer=120)
    assert got.winner is Seat.DEALER
    assert got.awards == (hands.Award(Seat.DEALER, 2, 'heels'),)
    assert got.scores[Seat.DEALER] == 122


def test_the_pone_can_count_out_before_the_dealer_counts_a_bigger_hand():
    """
    §3.4's consequence, and the reason the show order is a rule rather than a presentation choice:
    the dealer's hand and crib are worth nothing if the pone crosses first.
    """
    got = run(dealt(*COUNTED), pone=100, dealer=100)
    assert got.winner is Seat.PONE, 'the pone counts 28 and crosses'
    assert not [a for a in got.awards if a.reason in ('show', 'crib')
                and a.seat is Seat.DEALER], "the dealer's 13 and the crib never happen"


def test_the_crib_is_worth_nothing_if_the_dealer_wins_on_their_own_hand():
    """The crib is event 6, so it is the one award a winning dealer never collects."""
    got = run(dealt(*COUNTED), dealer=108)
    assert got.winner is Seat.DEALER
    assert got.awards[-1] == hands.Award(Seat.DEALER, 13, 'show')
    assert not [a for a in got.awards if a.reason == 'crib']


# --- the same code at a smaller size ------------------------------------------------------------

def test_a_hand_at_a_lower_target_ends_sooner():
    """`target` is a parameter (§3.1), so a short game is the same code and not a special case."""
    short = Size(target=8)
    got = run(dealt('5H 6S 7D 8C 2H 3S', 'AH 4S 9D TC JS QD', 'KH'), size=short)
    assert got.over
    assert got.scores[got.winner] >= short.target

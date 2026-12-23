"""
The readable face of the kernels (M0, DESIGN.md §6.5).

These wrappers exist to convert and call. So the thing worth testing is not that they score
correctly -- `tests/jit` does that -- but that they **cannot disagree** with the kernels they wrap:
a breakdown that sums to its own total, a legality that matches `fits`, a hand whose resolution
matches the order kernel walking the same rows.

The full-hand walk is the composition check: it is the only place the discard, the cut, the play and
the three shows meet, and §5.3's order is what decides a hand near the target.
"""
import numpy as np
import pytest

from version_6.src.jit import awards as tariff
from version_6.src.jit import play as kernel
from version_6.src.rules import cards, show
from version_6.src.rules.hand import Deal, Hand
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import MINI, NARROW, STANDARD, TINY


@pytest.mark.parametrize('size', [STANDARD, MINI, TINY, NARROW])
def test_parse_and_render_round_trip_over_the_whole_deck(size):
    for card in range(size.deck):
        assert cards.parse(cards.render(card, size), size) == card


def test_rendering_refuses_a_card_the_deck_does_not_have():
    with pytest.raises(ValueError):
        cards.render(STANDARD.deck, STANDARD)
    with pytest.raises(ValueError):
        cards.parse('KS', MINI)


def test_a_breakdown_sums_to_its_own_total():
    """The parts and the whole read the same kernels, so they cannot drift apart."""
    rng = np.random.default_rng(0)
    for _ in range(400):
        pick = rng.choice(STANDARD.deck, size=STANDARD.kept + 1, replace=False).tolist()
        for crib in (False, True):
            got = show.breakdown(pick[:-1], pick[-1], STANDARD, is_crib=crib)
            assert got['total'] == show.score(pick[:-1], pick[-1], STANDARD, is_crib=crib)
            assert got['total'] == sum(v for k, v in got.items() if k != 'total')


def test_a_show_refuses_a_starter_it_already_holds():
    held = cards.hand('5C 5D 5S JH', STANDARD)
    with pytest.raises(ValueError):
        show.score(held, cards.parse('5C', STANDARD), STANDARD)


def test_legality_matches_the_kernel_rather_than_restating_it():
    rng = np.random.default_rng(1)
    rules = tariff.rules_of(STANDARD)
    for _ in range(200):
        deal = rng.choice(STANDARD.deck, size=2 * STANDARD.kept, replace=False).tolist()
        play = Play(deal[:STANDARD.kept], deal[STANDARD.kept:], STANDARD)
        while not play.spent:
            play.settle()
            if play.spent:
                break
            seat = play.turn
            legal = play.legal(seat)
            assert legal, 'the seat to act can always act'
            for card in play.held(seat):
                want = bool(kernel.fits(play.total, card // STANDARD.suits, rules))
                assert (card in legal) is want
            play.lay(legal[int(rng.integers(0, len(legal)))])


def test_an_illegal_lay_raises_rather_than_writing_nonsense():
    """
    At thirty the pone holds an ace it may lay and a two it may not.

    Four face cards would not do it: three of them reach thirty, neither seat can answer, and the
    go resets the count -- so the fourth is legal after all.
    """
    play = Play(cards.hand('KC QC AC 2C', STANDARD), cards.hand('KD QD 5D 6D', STANDARD), STANDARD)
    play.lay(cards.parse('KC', STANDARD))
    play.lay(cards.parse('KD', STANDARD))
    play.lay(cards.parse('QC', STANDARD))
    assert play.total == 30 and play.turn is Seat.PONE, 'the dealer could not answer'
    assert play.floors[1] == 1, 'and declining proved it holds no ace'
    with pytest.raises(ValueError):
        play.lay(cards.parse('2C', STANDARD))
    play.lay(cards.parse('AC', STANDARD))


def test_a_lay_refuses_a_card_the_seat_does_not_hold():
    """
    The other half of what `lay` checks, and the half the slot lookup now answers.

    Three ways to not hold a card -- the opponent's, one already played, and one nobody was dealt
    -- all of which would fit the count, so only the holding test can reject them.
    """
    play = Play(cards.hand('AC 2C 3C 4C', STANDARD), cards.hand('AD 2D 3D 4D', STANDARD), STANDARD)
    play.lay(cards.parse('AC', STANDARD))
    play.lay(cards.parse('AD', STANDARD))
    assert play.turn is Seat.PONE and play.total == 2
    for name in ('2D', 'AC', '9H'):
        card = cards.parse(name, STANDARD)
        assert kernel.fits(play.total, card // STANDARD.suits, tariff.rules_of(STANDARD))
        with pytest.raises(ValueError):
            play.lay(card)
    assert play.held(Seat.PONE) == cards.hand('2C 3C 4C', STANDARD), 'and nothing left the hand'


def test_copy_branches_without_touching_the_original():
    play = Play(cards.hand('AC 2C 3C 4C', STANDARD), cards.hand('AD 2D 3D 4D', STANDARD), STANDARD)
    play.lay(cards.parse('AC', STANDARD))
    branch = play.copy()
    branch.lay(branch.legal(branch.turn)[0])
    assert play.total == 1 and len(play.played) == 1
    assert branch.total > 1 and len(branch.played) == 2


def played_out(board=(0, 0)):
    """One whole hand, laid lowest-legal-first so the line is deterministic."""
    hand = Hand(Deal(cards.hand('5C 5D 5S JH 2C 3C', STANDARD),
                     cards.hand('TH TS 2H 2S 7D 8D', STANDARD)), STANDARD, board=board)
    hand.discard(Seat.PONE, cards.hand('2C 3C', STANDARD))
    hand.discard(Seat.DEALER, cards.hand('7D 8D', STANDARD))
    hand.turn_starter(cards.parse('5H', STANDARD))
    while not hand.play.spent:
        hand.lay(hand.play.legal(hand.play.turn)[0])
    return hand


def test_a_whole_hand_counts_what_its_parts_count():
    hand = played_out()
    assert cards.show(hand.kept(Seat.PONE), STANDARD) == '5C 5D 5S JH'
    assert hand.shows().tolist() == [29, 8, 6], 'the pone has the perfect hand'
    got = hand.resolve()
    pegs = sum(points for seat, points, _ in hand.pegs if seat is Seat.PONE)
    assert got['pone'] == pegs + 29
    assert got['winner'] is None


def test_the_crib_is_counted_as_a_crib():
    """A four-card flush in the crib scores nothing, where the same four in hand score four."""
    four = cards.hand('AS 3S 7S 9S', STANDARD)
    starter = cards.parse('KC', STANDARD)
    assert show.score(four, starter, STANDARD, is_crib=False) == 4
    assert show.score(four, starter, STANDARD, is_crib=True) == 0


def test_the_order_decides_a_hand_near_the_target():
    """The pone shows first, so at this board the pone wins and the dealer never counts."""
    hand = played_out(board=(118, 100))
    got = hand.resolve()
    pegs = sum(points for seat, points, _ in hand.pegs if seat is Seat.DEALER)
    assert got['winner'] is Seat.PONE
    assert hand.shows()[1] > 0 and hand.shows()[2] > 0, 'the dealer had a show and a crib to lose'
    assert got['dealer'] == 100 + pegs, 'it pegged, then the pone crossed before it could count'


def test_heels_is_not_nobs():
    """Cutting a jack pays the dealer two; holding one of the cut suit pays the holder one."""
    hand = Hand(Deal(cards.hand('AC 2C 3D 4D 5H 6H', STANDARD),
                     cards.hand('AS 2S 3S 4S 5S 6S', STANDARD)), STANDARD)
    hand.discard(Seat.PONE, cards.hand('5H 6H', STANDARD))
    hand.discard(Seat.DEALER, cards.hand('5S 6S', STANDARD))
    got = hand.turn_starter(cards.parse('JH', STANDARD))
    assert got == ((Seat.DEALER, 2, 'heels'),)
    assert show.breakdown(hand.kept(Seat.PONE), cards.parse('JH', STANDARD),
                          STANDARD)['nobs'] == 0, 'nobody held a jack, so no nobs'

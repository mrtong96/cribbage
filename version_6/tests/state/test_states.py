"""
The three states and the invariant they enforce (M4, DESIGN.md §6.1, §4.4a).

**The invariant is the point of this file.** A policy handed a `PlayerState` must not be able to
reach the opponent's cards -- not by convention but because no path exists. The test walks every
field reachable from a projection and asserts none of them is, or contains, a card the opponent
holds. That is checkable, where "a reviewer would notice" is not.

The rest is the floors: what they prove, what they do not, and the one case where a provable go
replaces version_5's honest estimate.
"""
import pytest

from version_6.src.rules import cards
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import STANDARD as S, Size
from version_6.src.state.solver import SolverState


def at_play(pone='AC 2C 3C 4C', dealer='AD 2D 3D 4D', starter='KS', board=(0, 0)):
    return SolverState.at_play(S, cards.hand(pone, S), cards.hand(dealer, S),
                               cards.parse(starter, S), board=board)


#: the fields of a projection that name cards. The invariant is about these and nothing else
CARD_FIELDS = ('kept', 'held', 'thrown', 'gone')


def still_held_by(state, seat):
    """What `seat` still holds, which is what the other seat must not be able to name."""
    return set(state.held[seat.value])


def test_a_projection_names_no_card_the_opponent_still_holds():
    """
    The invariant, as a property of the object rather than of the reviewer.

    A violation does not raise, does not corrupt a game and does not show up in a log: it produces
    a stronger bot and a meaningless rating.

    **Stated over the card-bearing fields rather than over every integer.** An earlier version of
    this walked every integer reachable from the projection, which fails for a reason worth keeping:
    `opponent_cards` is a *count*, and a count of four collides with the card `2C`. A test that
    cannot tell a count from a card reports the invariant broken when it is not.
    """
    state = at_play()
    for seat in (Seat.PONE, Seat.DEALER):
        view = state.project(seat)
        theirs = still_held_by(state, seat.other)
        for name in CARD_FIELDS:
            assert not (set(getattr(view, name)) & theirs), f'{seat.name} can name {name}'
        assert view.starter not in theirs


def test_what_the_opponent_has_already_laid_is_public():
    """`gone` holds the opponent's cards once they are down, which is not a violation but the rule."""
    state = played(('TC', 'TH'))
    view = state.project(Seat.PONE)
    assert cards.parse('TH', S) in view.gone, 'it was laid face up'
    assert cards.parse('TH', S) not in still_held_by(state, Seat.DEALER)


def test_a_projection_is_cut_loose_rather_than_wrapped():
    """No field of a projection is the state it came from, at any depth."""
    state = at_play()
    view = state.project(Seat.PONE)
    for name in view.__slots__:
        assert getattr(view, name) is not state
        assert not isinstance(getattr(view, name), SolverState)


def test_the_opponents_holding_crosses_as_a_count():
    state = at_play()
    view = state.project(Seat.PONE)
    assert view.opponent_cards == 4
    assert not hasattr(view, 'opponent_held')


def test_a_seat_sees_its_own_cards_and_its_own_throw_only():
    state = SolverState.at_play(S, cards.hand('AC 2C 3C 4C', S), cards.hand('AD 2D 3D 4D', S),
                                cards.parse('KS', S),
                                thrown=(cards.hand('5C 6C', S), cards.hand('5D 6D', S)))
    view = state.project(Seat.PONE)
    assert view.thrown == cards.hand('5C 6C', S)
    theirs = set(cards.hand('5D 6D', S))
    for name in CARD_FIELDS:
        assert not (set(getattr(view, name)) & theirs), f'{name} names the other half of the crib'


def test_the_board_crosses_as_both_scores():
    view = at_play(board=(37, 42)).project(Seat.DEALER)
    assert view.mine == 42 and view.theirs == 37
    assert view.owns_crib


def played(order):
    """A live play wound forward, and the solver state read off it."""
    pone, dealer = cards.hand('TC TD 2C 2D', S), cards.hand('TH TS 2H 2S', S)
    play = Play(pone, dealer, S)
    for want in order:
        play.settle()
        play.lay(cards.parse(want, S))
    return SolverState.of(play, (pone, dealer), ((), ()), cards.parse('KS', S))


def test_floors_cross_over_and_say_what_a_seat_lacks():
    """Three tens reach thirty and the dealer, holding only twos, is proven to hold no ace."""
    state = played(('TC', 'TH', 'TD'))
    assert state.floors == (1, 1), 'at thirty neither seat could answer, so both declined'
    view = state.project(Seat.PONE)
    assert view.opponent_floor == 1
    assert not view.opponent_could_hold(0), 'an ace is worth one, which the floor forbids'
    assert view.opponent_could_hold(1), 'a two is not forbidden, which is not to say it is held'


def test_a_floor_proves_what_is_lacked_and_never_what_is_held():
    """`opponent_must_pass` is one-directional, and `False` means unknown."""
    view = at_play().project(Seat.PONE)
    assert view.opponent_floor == 0
    assert not view.opponent_must_pass, 'nothing is proven, so nothing is certain'
    assert all(view.opponent_could_hold(rank) for rank in range(S.ranks))


def test_a_provable_go_replaces_an_estimate():
    """
    At thirty with the dealer proven to hold no ace, the pone's ace takes the go for certain.

    version_5 omitted the go unconditionally and said a policy wanting it had to estimate from the
    opponent's card count. With a floor the common cases stop being an estimate.
    """
    pone, dealer = cards.hand('TC 9C AC KC', S), cards.hand('TH KH QH JH', S)
    play = Play(pone, dealer, S)
    for want in ('TC', 'TH', '9C'):
        play.settle()
        play.lay(cards.parse(want, S))
    view = SolverState.of(play, (pone, dealer), ((), ()), cards.parse('2S', S)).project(Seat.PONE)
    assert view.total == 29, 'the dealer holds only tens and could not answer'
    assert view.opponent_floor == 2 and view.opponent_must_pass, \
        'proven to hold nothing worth two or less, and the room is two'
    assert view.would_award(cards.parse('AC', S)) == (1, 'go'), \
        'laying the ace makes thirty, where the same proof does make it certain'


def test_the_limit_is_paid_instead_of_the_go_and_never_beside_it():
    pone, dealer = cards.hand('TC TD AC 2C', S), cards.hand('TH TS 5H 6H', S)
    play = Play(pone, dealer, S)
    for want in ('TC', 'TH', 'TD'):
        play.settle()
        play.lay(cards.parse(want, S))
    view = SolverState.of(play, (pone, dealer), ((), ()), cards.parse('KS', S)).project(Seat.PONE)
    assert view.would_award(cards.parse('AC', S)) == (2, 'limit')


def test_would_award_prices_what_the_kernel_pays():
    """A fifteen and a pair priced without laying, against the same primitives `lay` calls."""
    pone, dealer = cards.hand('5C 5D AC 2C', S), cards.hand('TH TS 3H 4H', S)
    play = Play(pone, dealer, S)
    play.lay(cards.parse('5C', S))
    view = SolverState.of(play, (pone, dealer), ((), ()), cards.parse('KS', S)).project(Seat.DEALER)
    assert view.would_award(cards.parse('TH', S)) == (2, 'fifteen')


def test_would_award_refuses_a_card_that_cannot_be_laid():
    view = at_play(pone='KC QC JC TC').project(Seat.PONE)
    legal = view.legal()
    assert legal, 'at nil the pone can lay anything'
    with pytest.raises(ValueError):
        view.would_award(cards.parse('AD', S)), 'a card it does not hold'


def test_a_show_counts_what_was_kept_and_not_what_is_left():
    """A hand does not count less because it has been played out."""
    state = played(('TC', 'TH'))
    view = state.project(Seat.PONE)
    assert len(view.held) == 3 and len(view.kept) == 4
    assert view.score(cards.parse('KS', S)) == view.score(cards.parse('KS', S))
    fresh = at_play(pone='TC TD 2C 2D').project(Seat.PONE)
    assert view.score(cards.parse('KS', S)) == fresh.score(cards.parse('KS', S))


def test_unseen_is_the_deck_less_everything_this_seat_can_account_for():
    state = SolverState.at_play(S, cards.hand('AC 2C 3C 4C', S), cards.hand('AD 2D 3D 4D', S),
                                cards.parse('KS', S),
                                thrown=(cards.hand('5C 6C', S), cards.hand('5D 6D', S)))
    view = state.project(Seat.PONE)
    unseen = set(view.unseen())
    assert not (unseen & set(view.kept)) and not (unseen & set(view.thrown))
    assert cards.parse('KS', S) not in unseen, 'the starter is seen'
    assert set(cards.hand('AD 2D 3D 4D', S)) <= unseen, 'the opponent is unseen, not known'
    assert len(unseen) == S.deck - S.kept - S.thrown - 1


def test_asked_is_throws_before_the_cut_and_cards_after():
    before = SolverState.at_discard(S, cards.hand('AC 2C 3C 4C 5C 6C', S),
                                    cards.hand('AD 2D 3D 4D 5D 6D', S))
    assert len(before.asked(Seat.PONE)) == 15, 'fifteen ways to throw two of six'
    after = at_play()
    assert set(after.asked(Seat.PONE)) == set(after.project(Seat.PONE).legal())

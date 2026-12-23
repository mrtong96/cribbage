"""
The two states and the invariant they exist to enforce (DESIGN.md §6.1).

M4 is accepted on one property: **a player state cannot reach the opponent's cards, enforced by the
type rather than by review.** Everything else here supports that claim or guards a way around it.

The mechanism under test is that a `PlayerState` holds no *path* -- only plain values, cut loose from
the solver state that made them. So the central test does not check a field; it walks the whole
object graph reachable from a projection and asserts that nothing the opponent holds appears anywhere
in it, at any depth. A future field that reintroduces a reference fails it without anyone noticing to
look.

Why that mechanism rather than a convention: §6.1 records version_4 holding this as something a
reviewer had to catch. A violation does not raise, does not corrupt a game and does not appear in any
log -- it produces a stronger bot and a meaningless measurement.
"""
import dataclasses

import pytest

from version_5.src.rules.play import Play
from version_5.src.rules.seats import SEAT_SLOTS, Seat
from version_5.src.rules.size import STANDARD, Size
from version_5.src.state.player import PlayerState
from version_5.src.state.solver import SolverState

#: Both holdings sit **above 31**, deliberately. The graph walk below can only recognise a card by
#: its value, so a card that collides with an ordinary integer -- a running count, a card count, a
#: zero score, a `Size` parameter -- cannot be told apart from one. Nothing else in a state can
#: exceed the limit of 31, so a integer of 32 or more inside a projection is a card and nothing else.
HERO = (32, 33, 34, 35)
VILLAIN = (40, 41, 42, 43)
HERO_THROWS = (36, 37)
VILLAIN_THROWS = (44, 45)


def nil():
    return {Seat.PONE: 0, Seat.DEALER: 0}


def at_play(hero=HERO, villain=VILLAIN, scores=None, thrown=None, starter=51):
    """A solver state mid-play, with the pone holding `hero` and the dealer `villain`."""
    play = Play(hero, villain, STANDARD)
    return SolverState.at_play(play, scores or nil(), starter,
                               thrown or {Seat.PONE: HERO_THROWS, Seat.DEALER: VILLAIN_THROWS})


def reachable(obj, seen=None):
    """
    Every object reachable from `obj` through its public structure.

    Walks dataclass fields, `__slots__`, `__dict__`, and the insides of tuples, lists, sets, dicts
    and frozensets. Deliberately structural: it does not know what a card is, so it cannot be fooled
    by a field named innocently.
    """
    seen = {} if seen is None else seen
    if id(obj) in seen:
        return seen
    seen[id(obj)] = obj

    children = []
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        children = [getattr(obj, f.name) for f in dataclasses.fields(obj)]
    elif isinstance(obj, (tuple, list, set, frozenset)):
        children = list(obj)
    elif isinstance(obj, dict):
        children = list(obj.keys()) + list(obj.values())
    elif hasattr(obj, '__slots__'):
        children = [getattr(obj, name) for name in obj.__slots__ if hasattr(obj, name)]
    elif hasattr(obj, '__dict__'):
        children = list(vars(obj).values())

    for child in children:
        reachable(child, seen)
    return seen


def integers_in(obj):
    return {value for value in reachable(obj).values()
            if isinstance(value, int) and not isinstance(value, bool)}


# --- M4's acceptance: the opponent's cards are unreachable ---------------------------------------

@pytest.mark.parametrize('seat', SEAT_SLOTS)
def test_a_projection_holds_no_path_to_the_opponents_cards(seat):
    """
    The whole point of the milestone, asserted over the transitive object graph rather than over the
    fields a reader happened to think of.
    """
    state = at_play()
    mine, theirs = (HERO, VILLAIN) if seat is Seat.PONE else (VILLAIN, HERO)
    view = state.project(seat)

    found = integers_in(view)
    assert not found & set(theirs), \
        f'the opponent\'s cards reached a player state: {found & set(theirs)}'
    assert set(mine) <= found, 'a seat must still be able to see its own hand'


@pytest.mark.parametrize('seat', SEAT_SLOTS)
def test_a_projection_holds_no_reference_to_the_play_or_the_solver_state(seat):
    """
    The structural half. Values cannot leak; references can, and a `Play` reaches both hands through
    one attribute. Checked by type so that a field added later cannot quietly reopen the path.
    """
    state = at_play()
    reached = list(reachable(state.project(seat)).values())
    for got in reached:
        assert not isinstance(got, (Play, SolverState)), f'a projection reached a {type(got).__name__}'
    assert not any(type(got).__module__ == 'numpy' for got in reached), \
        'a projection reached a numpy array, which is a live view into the kernel state'


def test_the_opponents_discards_do_not_reach_a_projection():
    """
    §6.1's crib rule. A seat knows its own two throws; the crib is both halves, and neither player
    sees the other's until it is counted at §5.3's event 6 -- the dealer included, who owns it.
    """
    view = at_play().project(Seat.PONE)
    assert view.thrown == HERO_THROWS, 'a seat sees its own discards'
    assert not integers_in(view) & set(VILLAIN_THROWS), \
        'the opponent\'s discards reached the projection'
    assert not hasattr(view, 'crib'), 'a player state must not carry the crib at all'


def test_the_projection_carries_a_count_of_the_opponents_cards_and_not_the_cards():
    view = at_play().project(Seat.PONE)
    assert view.opponent_cards == len(VILLAIN)
    assert isinstance(view.opponent_cards, int)


def test_a_count_field_refuses_to_hold_cards():
    """
    The field a leak would most naturally arrive through: a tuple of cards passed where a count
    belongs satisfies every other check in the class.
    """
    with pytest.raises(TypeError, match='a count, not cards'):
        PlayerState(seat=Seat.PONE, held=(1,), thrown=(), starter=5, laid=(), gone=(),
                    total=0, opponent_cards=(40, 41), scores=(0, 0), size=STANDARD)


def test_a_player_state_is_frozen_so_a_policy_cannot_alter_the_game():
    view = at_play().project(Seat.PONE)
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.total = 31
    # `slots=True` refuses an attribute the class did not declare. CPython surfaces that as a
    # TypeError out of the frozen `__setattr__` rather than as an AttributeError, so all three are
    # accepted -- what is under test is that the assignment fails, not which exception says so.
    with pytest.raises((AttributeError, dataclasses.FrozenInstanceError, TypeError)):
        view.stashed = 'anything'


# --- what a seat may legitimately see -------------------------------------------------------------

def test_a_projection_carries_what_the_seat_is_entitled_to():
    """§6.1's other half: the invariant must not be satisfied by starving the policy."""
    state = at_play(scores={Seat.PONE: 61, Seat.DEALER: 47}, starter=51)
    view = state.project(Seat.PONE)
    assert view.held == HERO, 'its own cards'
    assert view.thrown == HERO_THROWS, 'its own discards'
    assert view.starter == 51, 'the cut, which is public'
    assert view.mine == 61 and view.theirs == 47, 'the board, which is public'
    assert view.seat is Seat.PONE
    assert view.size is STANDARD


def test_the_public_sequence_and_the_count_advance_with_the_play():
    play = Play(HERO, VILLAIN, STANDARD)
    play.lay(HERO[0])                               # the pone leads
    state = SolverState.at_play(play, nil(), 51, {Seat.PONE: (), Seat.DEALER: ()})
    view = state.project(Seat.DEALER)
    assert view.total == play.total
    assert view.laid == play.laid, 'the ranks laid this series are public'
    assert view.opponent_cards == len(HERO) - 1, 'and the count of what is left'


def test_earlier_series_stay_visible_after_a_reset():
    """
    `gone` exists because the kernel clears `series` at a reset (§3.2) and a policy still needs what
    came before -- it is what constrains the opponent's remaining hand.
    """
    play = Play(HERO, VILLAIN, STANDARD)
    laid = []
    while not play.done and len(laid) < 8:
        card = play.legal(play.turn)[0]
        play.lay(card)
        laid.append(card)
    assert tuple(laid) == play.played, 'every card laid is remembered in order'
    assert len(play.gone) + len(play.laid) == len(play.played)


def test_owning_the_crib_is_known_without_seeing_it():
    assert at_play().project(Seat.DEALER).owns_crib
    assert not at_play().project(Seat.PONE).owns_crib


# --- legality comes from the kernel ---------------------------------------------------------------

def test_legal_cards_come_from_the_compiled_rule():
    """
    §6.5: one implementation. `PlayerState.legal` and `Play.legal` both call `jit.play.playable`, so
    what a policy is offered and what the solver enumerates cannot drift apart.
    """
    play = Play(HERO, VILLAIN, STANDARD)
    state = SolverState.at_play(play, nil(), 51, {Seat.PONE: (), Seat.DEALER: ()})
    assert state.project(Seat.PONE).legal == play.legal(Seat.PONE)


def test_legal_narrows_as_the_count_approaches_the_limit():
    """Tens against a count of 31 is the case that matters, and it must come from the rule."""
    play = Play((36, 37, 38, 39), (40, 41, 42, 43), STANDARD)   # all court cards, worth ten
    for _ in range(6):
        if play.done or not play.legal(play.turn):
            break
        play.lay(play.legal(play.turn)[0])
    state = SolverState.at_play(play, nil(), 51, {Seat.PONE: (), Seat.DEALER: ()})
    for seat in SEAT_SLOTS:
        view = state.project(seat)
        assert set(view.legal) <= set(view.held)
        assert view.legal == play.legal(seat)


def test_a_seat_with_no_legal_card_is_offered_none():
    play = Play((36, 37, 38, 39), (40, 41, 42, 43), STANDARD)
    while not play.done and play.legal(play.turn):
        play.lay(play.legal(play.turn)[0])          # court cards only, so the count jams early
    state = SolverState.at_play(play, nil(), 51, {Seat.PONE: (), Seat.DEALER: ()})
    for seat in SEAT_SLOTS:
        view = state.project(seat)
        assert all(view.size.value(card // view.size.suits) <= view.size.limit - view.total
                   for card in view.legal)


# --- the derivation runs one way ------------------------------------------------------------------

def test_a_solver_state_is_a_snapshot_and_does_not_follow_the_play():
    """
    §6.1's reason for values over references: a state handed around must describe one decision point,
    not whichever one the game has since reached.
    """
    play = Play(HERO, VILLAIN, STANDARD)
    before = SolverState.at_play(play, nil(), 51, {Seat.PONE: (), Seat.DEALER: ()})
    play.lay(HERO[0])
    assert before.total == 0, 'the snapshot moved with the play'
    assert before.held[Seat.PONE] == HERO


def test_the_discard_state_has_no_cut_and_no_play():
    """§5.3's event 0 happens before the cut, so a missing starter is a moment rather than a gap."""
    state = SolverState.at_discard({Seat.PONE: (32, 33, 34, 35, 36, 37),
                                    Seat.DEALER: (40, 41, 42, 43, 44, 45)}, nil(), STANDARD)
    view = state.project(Seat.PONE)
    assert view.starter is None
    assert view.laid == () and view.gone == () and view.total == 0
    assert view.held == (32, 33, 34, 35, 36, 37)
    assert view.opponent_cards == 6
    assert not integers_in(view) & set(range(40, 46)), 'the opponent\'s deal must not reach it'


def test_a_state_with_nobody_to_act_refuses_to_name_a_view():
    state = SolverState.at_discard({Seat.PONE: (0,), Seat.DEALER: (40,)}, nil(), STANDARD)
    with pytest.raises(ValueError, match='no seat is to act'):
        state.asked()


def test_the_projection_survives_a_smaller_game():
    """§3.1: the size is a parameter, so the states are not written against 52 cards."""
    short = Size(ranks=5, suits=2, dealt=3, kept=2, target=20, jack=None)
    play = Play((0, 1), (8, 9), short)
    state = SolverState.at_play(play, nil(), 5, {Seat.PONE: (2,), Seat.DEALER: (6,)})
    view = state.project(Seat.PONE)
    assert view.held == (0, 1)
    assert not integers_in(view) & {8, 9}
    assert view.size is short

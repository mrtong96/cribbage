"""
The stdlib renderer: what a person is shown, and what they are not.

Two things are worth holding the line on. **Hints are off by default** (§13.3) -- a default that is
only a default until someone wires the advice into the prompt. And **a number is shown with what it
is worth** (§13.4): the bucket rather than four decimals, and which side of the sweep the board is
on, because near the target is where version_5's advice is best and outside the band is where it is
the EV model in a unit it was not optimised for.
"""
import io

import pytest

from version_5.src.game import driver
from version_5.src.gui import terminal
from version_5.src.gui.human import Human
from version_5.src.ladder.rung import RandomPlayer
from version_5.src.rules import cards as cardmod
from version_5.src.rules.seats import Player, Seat
from version_5.src.rules.size import MINI as S
from version_5.src.rules.size import STANDARD
from version_5.src.state.player import PlayerState
from version_5.src.trainer.review import POINTS, WIN, Cost, Doubt, Review


def review(unit=WIN, cost=0.05, doubt=Doubt.NONE, epsilon=0.0, error=0.0):
    return Review(kind='discard', board=(0, 0), seat=Seat.PONE, chosen=(0, 1),
                  costs=(Cost((4, 5), 0.0, 0.0), Cost((0, 1), cost, cost * 20, error, doubt)),
                  unit=unit, epsilon=epsilon, doubt=doubt)


# --- what is said ------------------------------------------------------------------------------

def test_a_cost_is_bucketed_rather_than_printed_to_four_decimals():
    """§13.4: the decimals imply a resolution the model does not have."""
    assert terminal.bucket(0.001, WIN) == 'fine'
    assert terminal.bucket(0.01, WIN) == 'slight'
    assert terminal.bucket(0.4, WIN) == 'clear error'


def test_the_buckets_differ_by_unit():
    """
    A win probability lives in `[0, 1]` and a hand's points span tens, so one set of thresholds
    cannot serve both -- comparing a points cost to a `W` bar is §12.4's category error.
    """
    assert terminal.bucket(0.1, WIN) == 'clear error'
    assert terminal.bucket(0.1, POINTS) == 'fine'


def test_a_description_says_which_side_of_the_sweep_the_board_is_on():
    """§13.4's inverted caveat: the interface says which, because the answer changes as it grows."""
    inside = terminal.describe(review(doubt=Doubt.NONE))
    outside = terminal.describe(review(doubt=Doubt.FALLBACK))
    assert 'outside the swept band' in outside
    assert 'outside the swept band' not in inside


def test_a_description_carries_the_bar_it_was_gated_against():
    got = terminal.describe(review(epsilon=0.00123))
    assert 'bar 0.00123' in got and 'win' in got


def test_a_sampled_cost_shows_its_error():
    assert '+/- 0.0040' in terminal.describe(review(error=0.004))


def test_both_units_are_shown():
    """§12.4: the accurate one and the teachable one, on every decision."""
    got = terminal.describe(review(cost=0.05))
    assert 'W' in got and 'pts' in got


def test_a_decision_with_no_win_column_shows_points_alone():
    got = Review(kind='discard', board=(9, 9), seat=Seat.PONE, chosen=(0, 1),
                 costs=(Cost((4, 5), float('nan'), 0.0), Cost((0, 1), float('nan'), 2.2)),
                 unit=POINTS, doubt=Doubt.FALLBACK)
    text = terminal.describe(got)
    assert 'pts' in text and ' W ' not in text and 'nan' not in text


# --- what is not said --------------------------------------------------------------------------

def test_the_prompt_shows_no_advice_by_default():
    """
    §13.3's default, tested where it can actually be lost: in the prompt itself.

    A renderer that printed the solver's view beside every choice would turn the trainer into a
    copying exercise, and the review after the hand is the part that teaches.
    """
    out = io.StringIO()
    ask = terminal.asker(STANDARD, out=out, read=lambda: '1 2')
    state = PlayerState(Seat.PONE, cardmod.hand('5H 5S JD 2C 9H KD', STANDARD), (), None,
                        (), (), 0, 6, (0, 0), STANDARD)
    ask('discard', state, None)
    assert 'hints' not in out.getvalue()


def test_hints_are_offered_only_when_asked_for():
    out = io.StringIO()
    ask = terminal.asker(STANDARD, hints=True, out=out, read=lambda: '1 2')
    state = PlayerState(Seat.PONE, cardmod.hand('5H 5S JD 2C 9H KD', STANDARD), (), None,
                        (), (), 0, 6, (0, 0), STANDARD)
    ask('discard', state, None)
    assert 'hints are on' in out.getvalue()


def test_a_numbered_hand_is_sorted_and_parses_against_the_same_order():
    """
    **The invariant, not either half of it.** A person reads a sorted hand, so both the drawing
    and the parsing use `gui.human.shown` -- and the test that matters is that they agree, since
    a mismatch moves every position by a card without making a single illegal move.
    """
    from version_5.src.gui.human import parse_cards
    from version_5.src.state.player import PlayerState

    held = cardmod.hand('KD 2C 9H', STANDARD)
    state = PlayerState(Seat.PONE, held, (), None, (), (), 0, 3, (0, 0), STANDARD)

    got = terminal.show_hand(held, STANDARD, numbered=True)
    assert got == '[1] 2C  [2] 9H  [3] KD', 'a numbered hand is sorted'
    for position, symbol in ((1, '2C'), (2, '9H'), (3, 'KD')):
        assert parse_cards(str(position), state) == cardmod.hand(symbol, STANDARD)


def test_a_pile_keeps_the_order_it_was_laid_in():
    """A hand is sorted for reading; a pile is not, because its order is the information."""
    laid = cardmod.hand('KD 2C 9H', STANDARD)
    assert terminal.show_hand(laid, STANDARD) == 'KD 2C 9H'


# --- end to end --------------------------------------------------------------------------------

def test_the_renderer_drives_a_whole_game_with_a_person_in_it():
    """
    The only test that touches every join at once: parsing, legality, the driver's loop, and the
    hand boundary a renderer draws between hands.

    The person answers in positions, which is the shape a terminal actually produces -- passing
    cards would skip the parser this is partly here to exercise.
    """
    out = io.StringIO()

    def answer(kind, state, last):
        assert last is None, f'a scripted answer was rejected: {last}'
        return '1 2' if kind == 'discard' else '1'

    got = terminal.play(size=S, seed=4, opponent=RandomPlayer(S, seed=6), out=out,
                        you=Human(answer))
    assert got.record.winner is not None
    assert max(got.record.scores.values()) >= S.target
    assert 'wins' in out.getvalue()
    assert [turn.index for turn in got.turns] == list(range(len(got.record.hands)))


def test_the_renderer_drills_without_ever_starting_a_game():
    """§13.3's mode through the renderer: hands go by, and no score accumulates."""
    out = io.StringIO()

    def answer(kind, state, last):
        return '1 2' if kind == 'discard' else '1'

    got = terminal.drill(size=S, seed=4, opponent=RandomPlayer(S, seed=6), out=out,
                         hands=3, you=Human(answer))
    assert len(got.rounds) == 3
    assert all(one.result.winner is None for one in got.rounds)
    assert 'wins' not in out.getvalue()


def test_a_review_leads_with_points():
    """
    §12.4 keeps both units on every decision; **which one comes first is a separate question**.
    Win probability is the accurate unit and points is the one a person can act on, so points is
    the headline -- and the cost is still *gated* against whichever unit the model optimised.
    """
    got = terminal.describe(review(unit=WIN, cost=0.05))
    assert got.index('pts') < got.index(' W'), 'the teachable unit leads'
    assert '+1.00 pts / +0.0500 W' in got


def test_a_review_names_the_move_that_should_have_been_made():
    """'against X' reads as a comparison; a person needs the move said as one."""
    got = terminal.describe(review())
    assert 'best was' in got and 'you' in got

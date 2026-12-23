"""
The drill (DESIGN.md §4.6b): every hand from nil-nil, the role said before the deal and alternated
or pinned, stopping only between hands, and its headline what was given up rather than scored.
"""
import pytest

from version_6.src.bot import field
from version_6.src.game.view import Player
from version_6.src.gui.drill import Drill
from version_6.src.rules.size import CRAMPED
from version_6.src.trainer.advise import Advisor


@pytest.fixture(scope='module')
def seats(walked):
    ev, into, _ = walked
    return field.open_field(ev, CRAMPED, into), field.open_field(ev, CRAMPED)


def _drill(seats, **rest):
    one, two = seats
    one.reseed(1)
    two.reseed(2)
    return Drill({Player.FIRST: one, Player.SECOND: two}, CRAMPED, **rest)


def test_every_hand_is_dealt_from_nil_nil_and_the_role_alternates(seats):
    got = _drill(seats, seed=3).run(5)
    assert len(got) == 5 and all(turn.board == (0, 0) for turn in got)
    assert [turn.dealer for turn in got] == [Player.FIRST, Player.SECOND] * 2 + [Player.FIRST]


@pytest.mark.parametrize('first', [Player.FIRST, Player.SECOND])
def test_a_pinned_role_is_held_and_said_before_the_deal(seats, first):
    drill = _drill(seats, seed=3, first=first, rotate=False)
    assert drill.role_of(0, Player.FIRST) == ('dealer' if first is Player.FIRST else 'pone')
    assert {turn.dealer for turn in drill.run(3)} == {first}


def test_a_drill_is_one_seed_away_from_being_played_again(seats):
    one = [turn.record for turn in _drill(seats, seed=8).run(3)]
    two = [turn.record for turn in _drill(seats, seed=8).run(3)]
    assert one == two and one[0] != one[1], 'each hand is its own deal'


def test_stopping_is_read_between_hands(seats):
    drill = _drill(seats, seed=2)
    drill.on_hand = lambda turn: setattr(drill, 'stopping', len(drill.turns) == 2)
    assert len(drill.run()) == 2


def test_the_headline_is_what_was_given_up_per_hand(seats):
    one, _ = seats
    drill = _drill(seats, seed=4, advisor=Advisor(one, worlds=10))
    drill.run(3)
    line = drill.summary(Player.FIRST)
    assert 'EV model answers' in line and 'a hand' in line
    assert drill.mine(Player.FIRST) and not drill.mine(Player.SECOND)
    for turn in drill.turns:
        assert set(turn.running) == {Player.FIRST, Player.SECOND}
        assert sum(points for seat, points, _, done in turn.events if done) == \
            sum(turn.running.values())


def test_a_person_drills_through_the_terminal_and_is_told_the_role_first(seats):
    import io

    from version_6.src.gui import terminal
    from version_6.src.gui.human import Human

    one, _ = seats

    def ask(kind, state, last):
        return '1 2' if kind == 'discard' else str(sorted(state.held).index(state.legal()[0]) + 1)
    out = io.StringIO()
    got = terminal.drill(CRAMPED, one, Advisor(one, worlds=10), seed=3, out=out, you=Human(ask),
                         hands=2, role='pone')
    text = out.getvalue()
    assert len(got.turns) == 2 and text.startswith('drill: you are the pone first')
    assert 'next hand: you are the pone' in text and 'a hand' in text

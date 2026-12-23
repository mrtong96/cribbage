"""A person as a policy: answers parsed in the drawn order, refused rather than guessed."""
import pytest

from version_6.src.game.view import Seat, read
from version_6.src.gui.human import Human, Rejected, parse_cards, shown
from version_6.src.rules.size import STANDARD
from version_6.src.state.solver import SolverState

S = STANDARD


def _cards(text):
    return tuple(read(one, S) for one in text.split())


def _discard(six='KS 5H 2C JD 9H 5S'):
    cards = _cards(six)
    return SolverState.at_discard(S, cards, _cards('AC AD AH AS 2D 2H')).project(Seat.PONE)


def test_positions_index_the_sorted_hand_that_is_drawn():
    state = _discard()
    order = shown(state)
    assert list(order) == sorted(order)
    assert parse_cards('1 3', state) == (order[0], order[2])
    assert parse_cards('5h, jd', state) == _cards('5H JD'), 'lower case and commas are fine'
    assert parse_cards('5H JD', state) == _cards('5H JD')


def test_a_run_of_digits_past_the_hand_is_one_position_per_digit():
    state = _discard()
    order = shown(state)
    assert parse_cards('23', state) == (order[1], order[2])
    with pytest.raises(Rejected, match='not one of the 6'):
        parse_cards('27', state)


@pytest.mark.parametrize('answer, why', [('7C', 'do not hold'), ('9', 'not one of the 6'),
                                         ('5H 5H', 'named twice'), ('zz', 'neither'),
                                         ('', 'nothing')])
def test_an_answer_that_is_not_a_move_is_refused_with_a_reason(answer, why):
    with pytest.raises(Rejected, match=why):
        parse_cards(answer, _discard())


def test_a_throw_is_exactly_the_cards_named_and_a_wrong_count_is_asked_again():
    answers = iter(['5H', '5H 5S'])
    asked = []

    def ask(kind, state, last):
        asked.append((kind, last))
        return next(answers)
    got = Human(ask).choose(_discard())
    assert got == tuple(sorted(_cards('5H 5S')))
    assert asked == [('discard', None), ('discard', 'throw exactly 2 cards, not 1')]


def test_a_closed_stream_fails_rather_than_spinning():
    with pytest.raises(Rejected, match='3 answers'):
        Human(lambda *a: '', attempts=3).choose(_discard())

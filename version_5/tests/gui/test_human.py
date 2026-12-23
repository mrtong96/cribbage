"""
§13.1's human seat: a person answering the same questions a policy answers.

**What is being tested is the refusal to guess.** A misparsed answer that happens to name a legal
move plays a card the person did not choose, and nothing downstream reports it -- the game is
valid, the cards are accounted for, and the review prices a decision nobody made. So every shape
this module accepts is pinned, and so is every shape it rejects.
"""
import pytest

from version_5.src.gui.human import Human, Rejected, parse_cards, throws_for
from version_5.src.rules import cards as cardmod
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import STANDARD as S
from version_5.src.state.player import PlayerState


def holding(held, total=0, thrown=(), starter=None):
    return PlayerState(Seat.PONE, tuple(held), tuple(thrown), starter, (), (), total, 4,
                       (0, 0), S)


def hand_of(text):
    return cardmod.hand(text, S)


@pytest.fixture
def six():
    return holding(hand_of('5H 5S JD 2C 9H KD'))


# --- parsing -----------------------------------------------------------------------------------

def test_card_symbols_are_accepted(six):
    assert parse_cards('5H JD', six) == hand_of('5H JD')


def test_positions_index_the_sorted_hand(six):
    """
    One-based, against the **sorted** hand -- which is what a person is shown.

    The order is `shown`, not `state.held`, and the two differ: a renderer that drew one and
    parsed against the other would move every position by a card while keeping every move legal,
    so the person lays something they did not pick and nothing reports it.
    """
    from version_5.src.gui.human import shown

    assert shown(six) != six.held, 'this fixture must be unsorted for the test to mean anything'
    assert parse_cards('1 3', six) == (shown(six)[0], shown(six)[2])
    assert parse_cards('1 3', six) == hand_of('2C 5H')


def test_cards_already_chosen_are_accepted(six):
    """A click has a card and a terminal has a string; neither is forced through the other."""
    want = hand_of('2C KD')
    assert parse_cards(want, six) == want
    assert parse_cards(want[0], six) == (want[0],)


def test_a_symbol_is_tried_before_a_position(six):
    """
    `'10'` is the trap: read as positions it is two cards, and as a symbol it is not a card at all.

    Nothing in the standard deck renders as `10` -- the ten is `T` -- so this must be rejected
    rather than silently read as the first and the tenth card of a six-card hand.
    """
    with pytest.raises(Rejected):
        parse_cards('10', six)


def test_a_card_not_held_is_refused(six):
    with pytest.raises(Rejected, match='do not hold'):
        parse_cards('AS', six)


def test_a_card_named_twice_is_refused(six):
    """Otherwise a two-card throw could be one card counted twice."""
    with pytest.raises(Rejected, match='twice'):
        parse_cards('5H 5H', six)


def test_nonsense_is_refused_rather_than_guessed(six):
    for answer in ('', 'zz', '9 9 9 9 9 9 9'):
        with pytest.raises(Rejected):
            parse_cards(answer, six)


def test_a_position_outside_the_hand_is_refused(six):
    with pytest.raises(Rejected, match='cards you hold'):
        parse_cards('7', six)


def test_every_split_of_the_hand_is_offered(six):
    got = throws_for(six)
    assert len(got) == 15, '§5.4 has fifteen splits at the standard size'
    assert len(set(got)) == 15
    assert all(len(one) == S.thrown for one in got)


# --- the seat ----------------------------------------------------------------------------------

def test_a_discard_must_be_the_right_size(six):
    asked = []

    def ask(kind, state, last):
        asked.append(last)
        return '5H' if len(asked) == 1 else '5H JD'

    assert Human(ask).discard(six) == tuple(sorted(hand_of('5H JD')))
    assert asked[0] is None and 'exactly 2' in asked[1], 'the person is told why'


def test_the_seat_retries_until_the_answer_is_legal(six):
    answers = iter(['nonsense', 'AS 2C', '5H 5S'])

    def ask(kind, state, last):
        return next(answers)

    assert Human(ask).discard(six) == tuple(sorted(hand_of('5H 5S')))


def test_a_stream_that_never_answers_raises_rather_than_spinning(six):
    """End-of-file returns the empty string forever; a hang reads as the solver having stopped."""
    with pytest.raises(Rejected, match='none of them legal'):
        Human(lambda kind, state, last: '', attempts=5).discard(six)


def test_a_lay_past_the_limit_is_refused():
    """The count rule is the engine's, read through `state.legal` rather than restated here."""
    state = holding(hand_of('KD 2C'), total=25, starter=hand_of('3H')[0])
    assert set(state.legal) == set(hand_of('2C'))
    answers = iter(['KD', '2C'])
    got = Human(lambda kind, s, last: next(answers))
    assert got.choose(state) == hand_of('2C')[0]


def test_a_forced_lay_is_still_put_to_the_person():
    """
    §5.10 says one legal card is not a decision, and it is never priced as one -- but the card
    still has to go down visibly. A turn that passes without the person acting reads as the
    interface having skipped them.
    """
    state = holding(hand_of('2C'), total=25, starter=hand_of('3H')[0])
    assert len(state.legal) == 1

    asked = []

    def ask(kind, s, last):
        asked.append(kind)
        return '1'

    assert Human(ask).choose(state) == hand_of('2C')[0]
    assert asked == ['play'], 'the person was not asked'


def test_a_forced_lay_can_be_played_without_asking():
    """For a caller that wants §5.10's reading literally -- a script, or a bot seat."""
    state = holding(hand_of('2C'), total=25, starter=hand_of('3H')[0])

    def ask(kind, s, last):
        raise AssertionError('asked for a lay with one legal card')

    assert Human(ask, forced=False).choose(state) == hand_of('2C')[0]


def test_a_forced_lay_accepts_only_the_card_that_is_legal():
    """Being asked is not being offered a choice: the other cards are still refused."""
    state = holding(hand_of('2C KD'), total=25, starter=hand_of('3H')[0])
    assert len(state.legal) == 1
    answers = iter(['KD', '2C'])
    assert Human(lambda *a: next(answers)).choose(state) == hand_of('2C')[0]


def test_a_seat_with_nothing_legal_is_a_caller_error():
    state = holding(hand_of('KD QS'), total=25, starter=hand_of('3H')[0])
    assert state.legal == ()
    with pytest.raises(Rejected, match='should not have been asked'):
        Human(lambda *a: 'KD').choose(state)


def test_a_person_is_not_seeded(six):
    """Present because every player answers `reseed`, and a person has no stream to fix (§9.2)."""
    got = Human(lambda *a: '5H JD')
    assert got.reseed(11) is got

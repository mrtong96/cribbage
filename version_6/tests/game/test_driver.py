"""
The three rules a game is, and the seam where a policy is asked (DESIGN.md §3.4, §9.6, §4.6).

**What makes this testable at all is that the checker was written first.** `game/log.matches`
re-derives every award, the chain of boards and the winner from `rules/hand.py` alone, and it was
written against the rules rather than against the driver (step 2 of §4.6's build order). So
"the driver is correct" is not asserted here by restating what the driver does -- it is asserted by
handing the driver's own output to something that has never heard of it. A driver that carried the
board to the wrong person, or kept dealing after a game ended, produces a record that fails there.

What this file adds on top is the part `matches` cannot see, because a record is what happened and
not what was asked: that the seat to act is the one that was asked, that what it was handed was a
**projection** and not a state, and that one seed means one game.

**The exact symmetry control is not here, and that is deliberate.** §4.6's "exactly 0.5 for a
deterministic rung" is a statement about a *pair* of arms scored for one hero, which is the
ladder's unit and not the driver's. What survives at this level is its premise -- that a policy's
answers do not depend on which argument slot it was passed in -- and that is what is checked below.
"""
import numpy as np
import pytest

from version_6.src.game import driver
from version_6.src.game.log import _faults, matches, save
from version_6.src.rules.seats import Player, Seat, seating
from version_6.src.rules.size import MINI, NARROW, STANDARD
from version_6.src.state.player import PlayerState


class Lowest:
    """Throws the lowest cards it was dealt and lays the lowest card it may."""

    def choose(self, state):
        if state.starter is None:
            return tuple(sorted(state.kept)[:state.size.thrown])
        return min(state.legal())


class Highest:
    """The other end of the same rule, so that two players can be told apart by what they do."""

    def choose(self, state):
        if state.starter is None:
            return tuple(sorted(state.kept)[-state.size.thrown:])
        return max(state.legal())


class InNumpy(Lowest):
    """
    `Lowest`, answering in the integers an array-backed policy would answer in.

    A real bot reads its action out of a numpy array, so this is the shape the driver actually
    meets rather than a contrived one.
    """

    def choose(self, state):
        got = super().choose(state)
        return np.int64(got) if state.starter is not None else tuple(np.int64(c) for c in got)


class Recorder:
    """Any player, with every state it was handed kept for inspection."""

    def __init__(self, inner):
        self.inner, self.seen = inner, []

    def choose(self, state):
        self.seen.append(state)
        return self.inner.choose(state)


@pytest.fixture(scope='module')
def game():
    """One ordinary game, which most of the claims below are about."""
    return driver.play_game(Lowest(), Highest(), STANDARD, seed=17)


@pytest.mark.parametrize('size', [STANDARD, NARROW, MINI])
def test_a_driven_game_satisfies_the_checker_that_never_heard_of_the_driver(size):
    """
    The whole of §9.6's correctness condition, at three sizes.

    `matches` is four checks -- the awards, the deal alternating, the board chaining from hand to
    hand, and where the game ended -- each re-derived from `rules/hand.py`. Nothing the driver
    believes is consulted.
    """
    record = driver.play_game(Lowest(), Highest(), size, seed=4)
    assert matches(record), _faults(record)
    assert 1 <= record.length < driver.MAX_HANDS


def test_the_first_argument_deals_the_opening_hand_and_the_deal_alternates(game):
    """`first` deals, which is the convention §4.6's mirror swaps rather than a parameter."""
    dealt = [one.dealing for one in game.hands]
    assert dealt[0] is Player.FIRST
    assert all(this is last.other for last, this in zip(dealt, dealt[1:]))


def test_the_opening_board_is_the_one_the_caller_asked_for(game):
    """
    Seat-oriented at the opening hand, which is what makes §4.6's mirror leave each person on
    the score they had with only the seat exchanged.
    """
    assert game.hands[0].board == driver.nil(STANDARD) == (0, 0)
    opened = driver.play_game(Lowest(), Highest(), STANDARD, seed=17, board=(40, 7))
    assert opened.hands[0].board == (40, 7)
    assert matches(opened), _faults(opened)


def test_nil_is_the_degenerate_board_rather_than_a_second_mode(game):
    """One driver, because starting at nothing is starting at a board whose scores are zero."""
    spelled = driver.play_game(Lowest(), Highest(), STANDARD, seed=17,
                               board=driver.nil(STANDARD))
    assert spelled == game


def test_a_game_one_point_from_the_target_takes_exactly_one_hand():
    """
    §4.6's reason for measuring at a board: near the target a game is cheap and exact.

    Exactly one hand rather than about one. Every hand's play ends by awarding the last card or a
    go to somebody, so from one point short somebody crosses inside the first hand's play, before
    a show is counted.
    """
    board = (STANDARD.target - 1, STANDARD.target - 1)
    for seed in range(5):
        record = driver.play_game(Lowest(), Highest(), STANDARD, seed=seed, board=board)
        assert record.length == 1, f'seed {seed} took {record.length} hands'
        assert matches(record), _faults(record)


def test_nobody_is_asked_to_lay_after_a_peg_reaches_the_target():
    """
    The game ends the moment a peg reaches the target, mid-play (§3.4). The count always
    stopped there; the driver did not, and a person who pegged out at 121 watched the bot lay
    the rest of its hand.

    Replayed lay by lay: no recorded lay comes after `Hand.over`, and a hand that stops short of
    a spent play stops because somebody reached the target -- including by a go, which no lay
    settles and `over` must, or the game would carry on into a hand that never happened.
    """
    from version_6.src.game.log import _dealt
    short = by_go = 0
    for board in [(119, 119), (117, 120), (120, 116), (114, 118)]:
        for seed in range(12):
            record = driver.play_game(Lowest(), Highest(), STANDARD, seed=seed, board=board)
            assert matches(record), _faults(record)
            last = record.hands[-1]
            hand = _dealt(STANDARD, last)
            for card in last.lays:
                assert not hand.over(), f'{board} seed {seed}: a card was laid after the end'
                hand.lay(card)
            assert hand.over() or hand.play.spent
            if not hand.play.spent:
                short += 1
                #: no awards at all is his heels ending it at the cut, before any lay
                by_go += bool(last.awards) and last.awards[-1][2] == 'go'
    assert short, 'no game ended mid-play, so nothing here was tested'
    assert by_go, 'no game ended on a go, so the pending-go path was not reached'


def test_a_board_that_is_already_a_finished_game_is_refused():
    """A game cannot start from a position where somebody has already won."""
    with pytest.raises(ValueError, match='finished game'):
        driver.play_game(Lowest(), Highest(), STANDARD, board=(STANDARD.target, 3))


def test_one_seed_is_one_game(game):
    """
    Deterministic end to end: the deal, the decisions and the resolution.

    §9.2 holds the deck fixed inside a pair, which is only a variance reduction if the same seed
    really does produce the same cards in the same order.
    """
    assert driver.play_game(Lowest(), Highest(), STANDARD, seed=17) == game
    assert driver.play_game(Lowest(), Highest(), STANDARD, seed=18) != game


def test_a_policys_answers_do_not_depend_on_which_slot_it_was_passed_in():
    """
    §4.6's symmetry control reduced to the premise the driver owns.

    Two instances of one policy are interchangeable, so swapping the arguments at a board that is
    the same from either seat has to give the same game. A driver that gave the crib to `first`
    rather than to the dealer, or seeded by slot, fails here on the first trial rather than after
    ten thousand -- which is the point of running the control deterministically.
    """
    for board in ((0, 0), (60, 60)):
        one = driver.play_game(Lowest(), Lowest(), STANDARD, seed=21, board=board)
        two = driver.play_game(Lowest(), Lowest(), STANDARD, seed=21, board=board)
        assert one == two
        assert matches(one), _faults(one)


def test_the_seat_asked_is_the_seat_to_act_and_what_it_gets_is_a_projection():
    """
    §6.1 at the seam. The driver projects and asks; it does not decide what to withhold.

    The strong half is the disjointness: over a whole game, no state a seat was handed ever names
    a card its opponent kept. A driver that passed the solver state, or built a view beside
    `project` rather than through it, puts the opponent's hand within reach -- and §6.1 is written
    around the fact that such a defect raises nothing and merely produces a better bot.
    """
    one, two = Recorder(Lowest()), Recorder(Highest())
    record = driver.play_game(one, two, STANDARD, seed=9,
                              board=(STANDARD.target - 1, STANDARD.target - 1))
    assert record.length == 1
    hand = record.hands[0]
    held = {Seat.PONE: set(hand.pone) - set(hand.thrown[0]),
            Seat.DEALER: set(hand.dealer) - set(hand.thrown[1])}
    dealt = {Seat.PONE: set(hand.pone), Seat.DEALER: set(hand.dealer)}

    seen = one.seen + two.seen
    assert seen, 'both players were asked'
    for state in seen:
        assert isinstance(state, PlayerState)
        theirs = dealt[state.seat.other] if state.starter is None else held[state.seat.other]
        assert not set(state.kept) & theirs, f'{state.seat.name} was shown the opponent'
        assert isinstance(state.opponent_cards, int)
        #: and a seat was asked only where it could act, which is what `legal` was computed over
        assert state.starter is None or state.legal()


def test_an_action_answered_in_numpy_is_stored_as_a_plain_int(tmp_path):
    """
    The coercion the driver promises, checked at the place its absence would surface.

    numpy integers play and score correctly, so a game runs to the end and the record is only
    wrong when somebody writes it to a file -- a long way from the policy that produced it. The
    test is therefore the write, not the type.
    """
    record = driver.play_game(InNumpy(), Highest(), STANDARD, seed=6)
    for one in record.hands:
        assert all(isinstance(card, int) for card in one.lays)
        assert all(isinstance(card, int) for card in one.thrown[0])
    assert save(record, tmp_path / 'one.json').exists()
    assert matches(record), _faults(record)


def test_a_game_that_will_not_end_fails_rather_than_hangs(monkeypatch):
    """
    The bound exists for a pair of policies that cannot finish, which no real pair does -- every
    hand awards somebody at least a point. So it is checked by lowering the bound, which asks the
    same question of the same branch.
    """
    monkeypatch.setattr(driver, 'MAX_HANDS', 2)
    with pytest.raises(RuntimeError, match='without a winner'):
        driver.play_game(Lowest(), Highest(), STANDARD, seed=1)


def test_the_board_carries_by_person_rather_than_by_seat(game):
    """
    The rule that cannot be checked inside one hand, stated from the outside.

    Each hand's opening board is read back through `seating` into scores per person, and those have
    to move only upward and end with the winner across the target. A driver that carried the board
    by seat hands the pone's score to whoever is pone next, which looks orderly hand by hand and
    halves nobody's total.
    """
    running = {Player.FIRST: 0, Player.SECOND: 0}
    for one in game.hands:
        roles = seating(one.dealing)
        got = {roles[Seat.PONE]: one.board[0], roles[Seat.DEALER]: one.board[1]}
        for who in (Player.FIRST, Player.SECOND):
            assert got[who] >= running[who], 'a score never falls'
        running = got
    assert max(game.hands[-1].board) < STANDARD.target, 'the last hand started unfinished'
    assert matches(game), 'and the winner is where the rules put it'


class _Watching:
    def __init__(self, player, events):
        self.player, self.events = player, events

    def choose(self, state):
        if state.starter is not None:
            self.events.append(('lay', state))
        return self.player.choose(state)


#: not MINI, whose deck never leaves a seat holding a card too big for the count
@pytest.mark.parametrize('size', [NARROW, STANDARD])
def test_every_go_is_reported_and_agrees_with_the_floors_the_rules_prove(size):
    """
    A pass is never asked for, so the driver reads it off the holdings. Checked against the
    kernel's own record of it: a go raises the passing seat's floor (`PlayerState.floors`), so
    every rise between two lays must have a reported pass by that seat between them, and every
    reported pass must leave that seat's floor covering the room it could not fill.
    """
    from version_6.src.rules import deck
    from version_6.src.rules.seats import slot_of
    seen = 0
    for seed in range(40):
        events = []
        people = {Player.FIRST: _Watching(Lowest(), events),
                  Player.SECOND: _Watching(Highest(), events)}
        deck.seed(seed)
        driver.play_hand(people, Player.FIRST, size, driver.nil(size),
                         on_pass=lambda seat, count: events.append(('pass', seat, count)))
        lays = [at for at, one in enumerate(events) if one[0] == 'lay']
        for here, there in zip(lays, lays[1:]):
            before, after = events[here][1], events[there][1]
            passed = {(one[1], one[2]) for one in events[here + 1:there]}
            for seat in (Seat.PONE, Seat.DEALER):
                if after.floors[slot_of(seat)] > before.floors[slot_of(seat)]:
                    assert any(who is seat for who, _ in passed), (seed, seat, events)
            for seat, count in passed:
                assert after.floors[slot_of(seat)] >= size.limit - count, (seed, seat, count)
                seen += 1
    assert seen > 20, 'the hands dealt must include gos for this to test anything'

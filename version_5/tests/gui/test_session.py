"""
§13's live session: one game, watched.

The arithmetic here is trivial and the **joins** are not. A hand is played by roles that alternate
and scored onto a board kept per person, so the two questions this file keeps asking are whether a
hand was priced at the board it was actually played from, and whether watching a game can change
it. §4.3 calls the first the source of seven version_3 bugs; the second is what makes every number
the trainer reports an observation rather than a participant.
"""
import pytest

from version_5.src.game import driver
from version_5.src.game.log import matches, replay
from version_5.src.gui.session import Session, Turn
from version_5.src.ladder.rung import RandomPlayer
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat, seating
from version_5.src.rules.size import MINI as S
from version_5.src.trainer.review import WIN, Cost, Review


class Stub:
    """
    An advisor that prices everything the same way, so the plumbing can be tested without a model.

    Real advisors need a solved board or a sampled rollout (§12.6); what this file is about is
    whether the right advisor reaches the right hand, which a constant answer tests better than an
    expensive one.
    """

    def __init__(self, board):
        self.board = board
        self.seen = []

    def discard(self, state, chosen):
        self.seen.append(('discard', tuple(self.board)))
        got = tuple(sorted(int(c) for c in chosen))
        return Review(kind='discard', board=self.board, seat=state.seat, chosen=got,
                      costs=(Cost(got, 0.0, 0.0), Cost((-1, -1), 0.02, 0.5)), unit=WIN)

    def choose(self, state, chosen):
        self.seen.append(('play', tuple(self.board)))
        return Review(kind='play', board=self.board, seat=state.seat, chosen=int(chosen),
                      costs=(Cost(int(chosen), 0.0, 0.0), Cost(-1, 0.03, 0.4)), unit=WIN)


def players():
    return {Player.FIRST: RandomPlayer(S, seed=4), Player.SECOND: RandomPlayer(S, seed=9)}


def advisors(made=None):
    """A factory that records which board each hand's advisor was built for."""
    made = [] if made is None else made

    def build(board, dealer):
        got = Stub(board)
        made.append((board, dealer))
        return got

    return build, made


# --- the contract ------------------------------------------------------------------------------

def test_watching_a_game_does_not_change_it():
    """
    §13.2: the wrapper observes and the players decide.

    Checked against the same game played unwatched from the same seed, rather than against a
    property of the record -- a wrapper that consumed a random draw would still produce a legal
    game, and only a comparison notices.
    """
    build, _ = advisors()
    watched = Session(players(), size=S, advisor_for=build, seed=17)
    watched.play()

    bare = driver.play_game(players(), size=S, seed=17)
    assert matches(watched.record, bare)
    assert matches(replay(watched.record), watched.record)


def test_a_session_with_no_advisors_still_plays():
    """A model that has not been built is a reason to show no advice, not to refuse to start."""
    got = Session(players(), size=S, seed=3)
    record = got.play()
    assert record.winner is not None
    assert got.reviews == [] and got.turns
    assert all(turn.reviews == {} for turn in got.turns)


def test_every_hand_is_priced_at_the_board_it_was_played_from():
    """
    **The §4.3 join.** `board` is by *seat* for that hand and the deal alternates, so the pone's
    score is the previous dealer's. Rebuilt here from the record independently of how the session
    does it, because a transposed board is a plausible number in a plausible place.
    """
    build, made = advisors()
    got = Session(players(), size=S, advisor_for=build, seed=23)
    got.play()

    running = dict(got.record.opening)
    assert len(made) >= len(got.record.hands)
    for (board, dealer), original in zip(made, got.record.hands):
        seats = seating(original.dealer)
        assert dealer is original.dealer
        assert board == (running[seats[Seat.PONE]], running[seats[Seat.DEALER]])
        running = dict(original.scores_after)


def test_a_turn_carries_the_board_the_hand_started_from_not_the_one_it_left():
    """
    The hook fires after the awards land, so the board has already moved by then.

    A `Turn` that reported the board after its own hand would place every review one hand late,
    which reads as a working session and mis-prices all of it.
    """
    build, _ = advisors()
    got = Session(players(), size=S, advisor_for=build, seed=5)
    got.play()

    running = dict(got.record.opening)
    for turn, original in zip(got.turns, got.record.hands):
        seats = seating(turn.dealer)
        assert turn.board == {seat: running[seats[seat]] for seat in SEAT_SLOTS}
        assert turn.running == dict(original.scores_after)
        running = dict(original.scores_after)


def test_the_deal_alternates_across_turns():
    """The pone of one hand is the dealer of the next (§5.6), and a renderer draws from that."""
    build, _ = advisors()
    got = Session(players(), size=S, advisor_for=build, seed=11)
    got.play()
    dealers = [turn.dealer for turn in got.turns]
    assert len(set(dealers)) == 2, 'the deal must alternate for this to be a real test'
    for a, b in zip(dealers, dealers[1:]):
        assert a is not b


def test_the_advisor_is_rebuilt_for_each_hand():
    """
    §12.5 is per board, so an advisor built once would price the last hand with the first
    hand's model. Each stub records the board it was built for; they must not all agree.
    """
    build, made = advisors()
    got = Session(players(), size=S, advisor_for=build, seed=29)
    got.play()
    boards = [board for board, _ in made]
    assert len(set(boards)) > 1, 'every hand got the same advisor'


def test_watching_one_seat_prices_only_that_seat():
    """A learner wants their own decisions; a debugger wants both, and the play is sampled."""
    build, _ = advisors()
    both = Session(players(), size=S, advisor_for=build, seed=31)
    both.play()

    build, _ = advisors()
    one = Session(players(), size=S, advisor_for=build, seed=31, watching=Player.FIRST)
    one.play()

    assert 0 < len(one.reviews) < len(both.reviews)
    assert all(Player.FIRST in turn.reviews and Player.SECOND not in turn.reviews
               for turn in one.turns if turn.reviews)


def test_reviews_are_split_by_the_hand_that_produced_them():
    """A review screen opens on one hand, so the session cannot hand back one undivided list."""
    build, _ = advisors()
    got = Session(players(), size=S, advisor_for=build, seed=13)
    got.play()
    assert sum(len(one) for turn in got.turns for one in turn.reviews.values()) == len(got.reviews)
    assert all(turn.reviews for turn in got.turns)


def test_the_hook_sees_each_hand_once_and_in_order():
    """What a renderer draws between hands, and it must not skip the one that ended the game."""
    seen = []
    build, _ = advisors()
    got = Session(players(), size=S, advisor_for=build, seed=7, on_hand=seen.append)
    got.play()
    assert [one.index for one in seen] == list(range(len(got.record.hands)))
    assert seen == got.turns


def test_the_summary_names_the_winner_and_what_was_given_up():
    """The stub always plays the best line, so a clean session says so rather than totalling."""
    build, _ = advisors()
    got = Session(players(), size=S, advisor_for=build, seed=19)
    got.play()
    text = got.summary()
    assert 'wins' in text
    assert 'nothing above the bar' in text, 'every stub review took the best line'


def test_a_summary_totals_only_what_it_reported():
    """
    The headline has to equal the sum of the decisions shown under it, or a reader goes looking
    for a difference that is not anything they did (§12.5).
    """
    class Costly:
        def discard(self, state, chosen):
            got = tuple(sorted(int(c) for c in chosen))
            return Review(kind='discard', board=(0, 0), seat=state.seat, chosen=got,
                          costs=(Cost((-1, -1), 0.0, 0.0), Cost(got, 0.4, 2.0)), unit=WIN)

        def choose(self, state, chosen):
            return Review(kind='play', board=(0, 0), seat=state.seat, chosen=int(chosen),
                          costs=(Cost(-1, 0.0, 0.0), Cost(int(chosen), 0.0, 0.0)), unit=WIN)

    got = Session(players(), size=S, advisor_for=lambda b, d: Costly(), seed=21)
    got.play()
    worth = got.mistakes
    assert worth, 'the discards are all mistakes here'
    assert f'{sum(one.cost.points for one in worth):.2f} pts' in got.summary()


# --- degrading ---------------------------------------------------------------------------------

class Declining:
    """An advisor that cannot price the play, which is a real state and not a broken one."""

    def discard(self, state, chosen):
        got = tuple(sorted(int(c) for c in chosen))
        return Review(kind='discard', board=(0, 0), seat=state.seat, chosen=got,
                      costs=(Cost(got, 0.0, 0.0),), unit=WIN)

    def choose(self, state, chosen):
        return None


def test_a_decision_nobody_could_price_is_counted_rather_than_swallowed():
    """
    §12.6's belief is the *model's*, so a seat that is not the model can lay cards the belief
    cannot explain and the play goes unpriced (`trainer.rollout.Inconsistent`).

    Declining is right. A summary that implied those decisions had been reviewed is not, so the
    count is part of the report.
    """
    got = Session(players(), size=S, advisor_for=lambda board, dealer: Declining(), seed=37)
    got.play()
    assert got.unpriced > 0, 'the stub declines every lay'
    assert all(one.kind == 'discard' for one in got.reviews)
    assert f'{got.unpriced} decision(s) could not be priced' in got.summary()


def test_a_seat_can_be_named_for_the_screen():
    """A served model uses `__slots__`, so the view layer cannot write a display name onto it."""
    got = Session(players(), size=S, seed=41, names={Player.SECOND: 'the bot'})
    assert got.name_of(Player.SECOND) == 'the bot'
    assert got.name_of(Player.FIRST) == 'RandomPlayer'

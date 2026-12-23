"""
§13.3's drill: hands from nil-nil, and the game that must not appear.

**The claim worth testing is a negative one.** The mode exists to remove the board, so what would
break it is the board coming back -- a running score carried between hands, a hand that ends
because someone "won", a review priced at a board that is not nil. Each of those would still look
like a working trainer.
"""
import pytest

from version_5.src.gui.drill import NIL, Drill, Round
from version_5.src.ladder.rung import RandomPlayer
from version_5.src.rules.seats import Player, Seat, seating
from version_5.src.rules.size import MINI as S
from version_5.src.trainer.review import WIN, Cost, Review


class Stub:
    """An advisor that records the board it was asked about."""

    def __init__(self, board):
        self.board = board

    def discard(self, state, chosen):
        got = tuple(sorted(int(c) for c in chosen))
        return Review(kind='discard', board=self.board, seat=state.seat, chosen=got,
                      costs=(Cost(got, 0.0, 0.0), Cost((-1, -1), 0.02, 0.9)), unit=WIN)

    def choose(self, state, chosen):
        return Review(kind='play', board=self.board, seat=state.seat, chosen=int(chosen),
                      costs=(Cost(int(chosen), 0.0, 0.0), Cost(-1, 0.01, 0.4)), unit=WIN)


def players():
    return {Player.FIRST: RandomPlayer(S, seed=2), Player.SECOND: RandomPlayer(S, seed=8)}


def advisors(seen=None):
    seen = [] if seen is None else seen

    def build(board, dealer):
        seen.append((board, dealer))
        return Stub(board)

    return build, seen


def test_the_board_never_moves():
    """
    **The mode's whole premise.** Every hand is played from nil-nil, so every hand is the same
    problem and hand two hundred is comparable to hand one.
    """
    build, seen = advisors()
    got = Drill(players(), size=S, advisor_for=build, seed=5)
    got.run(6)
    assert [board for board, _ in seen] == [(0, 0)] * 6


def test_no_hand_carries_a_score_into_the_next():
    """A running total is what a game has; a drill has a tally and they are not the same thing."""
    got = Drill(players(), size=S, seed=5)
    got.run(6)
    for one in got.rounds:
        assert one.result.scores[Seat.PONE] < S.target
        assert one.result.scores[Seat.DEALER] < S.target
        # scored from nil, so a hand's score *is* what it awarded
        assert sum(a.points for a in one.result.awards) == (
            one.result.scores[Seat.PONE] + one.result.scores[Seat.DEALER])


def test_no_hand_ends_the_contest():
    """§3.4 ends a game; there is no game here, so a winner would mean the board came back."""
    got = Drill(players(), size=S, seed=11)
    got.run(8)
    assert all(one.result.winner is None for one in got.rounds)


def test_the_role_alternates_so_both_halves_are_drilled():
    """Dealing and being dealt to are different problems (§13.3)."""
    got = Drill(players(), size=S, seed=3)
    got.run(6)
    dealers = [one.dealer for one in got.rounds]
    assert dealers == [Player.FIRST, Player.SECOND] * 3


def test_points_are_reported_by_the_role_the_person_held():
    """§4.3's join: a hand is scored per role and a tally is kept per person."""
    got = Drill(players(), size=S, seed=7)
    got.run(4)
    for one in got.rounds:
        seats = seating(one.dealer)
        for seat in (Seat.PONE, Seat.DEALER):
            assert one.points(seats[seat]) == one.result.scores[seat]
    for who in (Player.FIRST, Player.SECOND):
        assert got.scored(who) == sum(one.points(who) for one in got.rounds)


def test_reviews_split_by_hand_and_by_person():
    build, _ = advisors()
    got = Drill(players(), size=S, advisor_for=build, seed=13)
    got.run(4)
    assert len(got.rounds) == 4 and all(one.reviews for one in got.rounds)
    assert sum(len(some) for one in got.rounds for some in one.reviews.values()) == len(got.reviews)


def test_watching_one_person_prices_only_that_person():
    build, _ = advisors()
    both = Drill(players(), size=S, advisor_for=build, seed=17)
    both.run(4)
    build, _ = advisors()
    one = Drill(players(), size=S, advisor_for=build, seed=17, watching=Player.FIRST)
    one.run(4)
    assert 0 < len(one.reviews) < len(both.reviews)
    assert all(set(r.reviews) == {Player.FIRST} for r in one.rounds)


def test_a_drill_with_no_advisor_still_deals():
    """Same degradation rule as a session: no model is a reason to show no advice (§13.1)."""
    got = Drill(players(), size=S, seed=19)
    got.run(3)
    assert len(got.rounds) == 3 and got.reviews == []


def test_the_summary_counts_hands_and_never_a_score():
    got = Drill(players(), size=S, seed=23)
    got.run(5)
    text = got.summary()
    assert '5 hands' in text and 'points' in text
    assert 'wins' not in text, 'a drill has no winner to announce'


def test_the_deal_is_reproducible():
    """§9.2: a drilled hand has to be re-derivable, or a review of it cannot be re-run."""
    first = Drill(players(), size=S, seed=31)
    first.run(3)
    second = Drill(players(), size=S, seed=31)
    second.run(3)
    assert [one.deal for one in first.rounds] == [one.deal for one in second.rounds]

"""
§12.7's product: a logged game, replayed and priced.

The interesting failure is not in the pricing -- `test_rollout` and `test_review` own that -- but in
the **join between a player and a seat**. The deal alternates, so the pone of one hand is the dealer
of the next, and a board handed to an advisor at the transpose of where the hand was actually played
would produce confident, plausible, wrong advice on every second hand. §4.3 calls that the source of
seven version_3 bugs.
"""
import pytest

from version_5.src.game import driver
from version_5.src.game.log import matches, replay
from version_5.src.model import shows
from version_5.src.model.bot import Bot
from version_5.src.model.crib import crib_for
from version_5.src.model.discard import Discard, Pegging
from version_5.src.model.head import Head
from version_5.src.model.tabular import Tabular
from version_5.src.model.tail import Tail, boundary
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat, seating
from version_5.src.rules.size import MINI as S
from version_5.src.trainer.advise import Discarding
from version_5.src.trainer.session import Recorded, review_game


@pytest.fixture(scope='module')
def parts():
    frozen = Tabular(S)
    frozen.train(4_000, temperature=1.0, seed=1)
    head = Head(S, boundary(Tail(frozen), S))
    head.solve(120)
    crib = crib_for(S)
    policy = Discard(S, crib, Pegging.of(head), shows.table_for(S))
    return policy, crib, head, frozen


@pytest.fixture(scope='module')
def logged(parts):
    policy, _, head, frozen = parts
    return driver.play_game(
        {Player.FIRST: Bot(S, policy, head, frozen, seed=7, temperature=4.0),
         Player.SECOND: Bot(S, policy, head, frozen, seed=2)}, size=S, seed=31)


def advisors(parts, epsilon=0.0):
    policy, crib, _, _ = parts
    return lambda board, dealer: Discarding(S, policy, crib, grid=None, board=board,
                                            epsilon=epsilon)


def test_reviewing_a_game_does_not_change_it(logged, parts):
    """
    §13.2's contract at the session: the wrapper observes and the record decides.

    Checked against `log.replay`, which re-runs the same record with no advisor at all -- so if
    attaching one moved a single award, the two would differ.
    """
    got = review_game(logged, advisors(parts))
    assert matches(replay(logged), logged), 'the record does not even replay cleanly'
    assert len(got.hands) == len(logged.hands)
    for hand, original in zip(got.hands, logged.hands):
        assert hand.dealer is original.dealer


def test_each_hand_is_priced_at_the_board_it_was_played_from(logged, parts):
    """
    **The join §4.3 warns about.** `board` is by *seat* for that hand, and the deal alternates, so
    the pone's score is the previous dealer's. Reconstructed here from the record independently of
    how `review_game` does it, because a transposed board would look entirely reasonable.
    """
    seen = []
    def factory(board, dealer):
        seen.append((board, dealer))
        return Discarding(S, parts[0], parts[1], grid=None, board=board)

    review_game(logged, factory)
    running = dict(logged.opening)
    assert len(seen) == len(logged.hands)
    for (board, dealer), original in zip(seen, logged.hands):
        who = seating(original.dealer)
        assert dealer is original.dealer
        assert board == (running[who[Seat.PONE]], running[who[Seat.DEALER]])
        running = dict(original.scores_after)


def test_the_board_alternates_between_hands(logged):
    """
    The pone of one hand is the dealer of the next (§5.6), so a game's boards are not a monotone
    walk in either coordinate -- and a review that assumed they were would misplace every other
    one. Asserted on the record so the fixture cannot be degenerate.
    """
    dealers = [one.dealer for one in logged.hands]
    assert len(set(dealers)) == 2, 'the deal must alternate for this to be a real test'
    for a, b in zip(dealers, dealers[1:]):
        assert a is not b


def test_reviewing_one_seat_prices_only_that_seat(logged, parts):
    """
    A learner wants their own decisions; a debugger wants both. The difference is not cosmetic --
    the play is sampled at hundreds of rollouts a decision (§12.6), so reviewing one seat halves it.
    """
    both = review_game(logged, advisors(parts))
    one = review_game(logged, advisors(parts), seat=Player.FIRST)
    two = review_game(logged, advisors(parts), seat=Player.SECOND)
    assert len(one.reviews) + len(two.reviews) == len(both.reviews)
    assert 0 < len(one.reviews) < len(both.reviews)


def test_costs_add_over_the_whole_game(logged, parts):
    """§12.1: a session's cost is the sum of its per-decision costs, not a separate quantity."""
    got = review_game(logged, advisors(parts), seat=Player.FIRST)
    win, points = got.total()
    assert points == pytest.approx(sum(one.cost.points for one in got.reviews))
    assert len(got.reviews) == sum(len(h.reviews) for h in got.hands)


def test_the_bar_travels_with_the_board(logged, parts):
    """
    §12.5 is per state, so a session over boards with different exploitabilities gates each one
    against its own. Raising the bar everywhere must silence reports and never create them.
    """
    loose = review_game(logged, advisors(parts, epsilon=0.0), seat=Player.FIRST)
    strict = review_game(logged, advisors(parts, epsilon=100.0), seat=Player.FIRST)
    assert len(loose.mistakes) > 0
    assert strict.mistakes == []


def test_the_worst_decisions_come_back_ordered(logged, parts):
    """What a review screen opens on, and it is ordered by the unit the model optimised."""
    got = review_game(logged, advisors(parts), seat=Player.FIRST)
    worst = got.worst(3)
    assert worst == sorted(worst, key=lambda one: -one.given_up())
    assert all(one.reportable() for one in worst)


def test_a_recorded_player_answers_from_history_and_has_no_opinion():
    """It is not a policy: `reseed` is a no-op and the answers come out in order."""
    got = Recorded({Seat.PONE: (1, 2), Seat.DEALER: (3, 4)}, [9, 8, 7])
    assert got.reseed(11) is got

    class View:
        def __init__(self, seat):
            self.seat = seat

    assert got.discard(View(Seat.PONE)) == (1, 2)
    assert got.discard(View(Seat.DEALER)) == (3, 4)
    assert [got.choose(None), got.choose(None), got.choose(None)] == [9, 8, 7]

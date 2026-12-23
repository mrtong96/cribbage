"""
The award order, and who crossed first (M0, DESIGN.md §5.3, §5.6).

Every case here is about the *order*, because that is the only thing this module decides. The one
that matters most is the double crossing: both seats would reach the target, the totals are the same
whichever way you sum them, and the winner is not. A leaf that adds up points and compares cannot
tell these apart, which is why the order is compiled rather than left to a caller.
"""
import numpy as np

from version_6.src.jit import awards, hand
from version_6.src.oracle import exact
from version_6.src.rules.size import STANDARD as S


def rows(*triples):
    out = np.zeros((max(len(triples), 1), 3), dtype=np.int64)
    for i, (seat, points, reason) in enumerate(triples):
        out[i] = (seat, points, reason)
    return out, len(triples)


def resolved(heels, plays, shows, pone, dealer, target=S.target):
    plays, n = rows(*plays)
    out = np.zeros(hand.OUT_SLOTS, dtype=np.int64)
    block = hand.buffer(S)
    hand.resolve(heels, plays, n, np.array(shows, dtype=np.int64), pone, dealer, target, block, out)
    return dict(pone=int(out[hand.FINAL_PONE]), dealer=int(out[hand.FINAL_DEALER]),
                winner=int(out[hand.WINNER]), stopped=int(out[hand.STOPPED]))


def laddered(heels, plays, shows, target=S.target):
    """One hand's race, as `jit/hand.ladder` reads it."""
    plays, n = rows(*plays)
    block = hand.buffer(S)
    got = hand.sequence(heels, plays, n, np.array(shows, dtype=np.int64), block)
    rungs = np.zeros(target + 1, dtype=np.int64)
    return rungs, hand.ladder(block, got, rungs)


def test_the_ladder_answers_the_race_from_every_board():
    """
    **The claim the solved lattice rests on**: one walk of a hand decides it everywhere.

    `walk` resolves one board, so a caller asking about fourteen thousand of them walks the same
    rows fourteen thousand times. The ladder is the same answer read sideways -- the dealer's
    total at the moment the pone first reached each score -- and "the pone was first" is then
    `ladder[x] < y`. Checked against `walk` at **every** board rather than at a few, because the
    cases that part are the ones where both seats are close and those are a thin band.
    """
    plays = [(hand.PONE, 2, awards.FIFTEEN), (hand.DEALER, 6, awards.PAIR),
             (hand.PONE, 1, awards.LAST_CARD)]
    shows = [8, 7, 5]
    rungs, (got_pone, got_dealer) = laddered(True, plays, shows)
    assert (got_pone, got_dealer) == (2 + 1 + 8, 2 + 6 + 7 + 5), 'the totals, uncut'

    checked = 0
    for pone in range(S.target):
        for dealer in range(S.target):
            want = resolved(True, plays, shows, pone, dealer)
            x, y = S.target - pone, S.target - dealer
            if got_pone < x and got_dealer < y:
                assert want['winner'] == awards.NOBODY
                continue
            if got_pone >= x and got_dealer >= y:
                #: both would get there, so the order decides and the ladder is the order
                first = hand.PONE if rungs[x] < y else hand.DEALER
                assert want['winner'] == first, f'at ({pone}, {dealer}) the race was misread'
                checked += 1
            else:
                assert want['winner'] == (hand.PONE if got_pone >= x else hand.DEALER)
    assert checked > 50, 'and the band where both cross is really reached'


def test_a_ladder_reads_a_score_the_pone_passed_through():
    """
    A need the pone never stopped on is still a need it crossed, so the rung has to be filled.

    An award of six takes the pone past five scores at once; a ladder that only wrote the one it
    landed on would answer a board needing any of the other five with whatever was left there,
    and the entry above the pone's total is what a board it cannot reach reads.
    """
    rungs, (got_pone, got_dealer) = laddered(False, [(hand.DEALER, 4, awards.PAIR),
                                                     (hand.PONE, 6, awards.RUN)], [0, 0, 0])
    assert (got_pone, got_dealer) == (6, 4)
    assert list(rungs[:8]) == [0, 4, 4, 4, 4, 4, 4, 4], 'four was standing for all six of them'


def test_the_order_is_heels_play_pone_dealer_crib():
    plays, n = rows((hand.PONE, 1, awards.LAST_CARD))
    block = hand.buffer(S)
    got = hand.sequence(True, plays, n, np.array([4, 6, 8], dtype=np.int64), block)
    assert got == 5
    assert [int(block[i, awards.REASON]) for i in range(got)] == [
        awards.HEELS, awards.LAST_CARD, awards.SHOW, awards.SHOW, awards.CRIB]
    assert [int(block[i, awards.SEAT]) for i in range(got)] == [
        hand.DEALER, hand.PONE, hand.PONE, hand.DEALER, hand.DEALER]


def test_no_heels_where_the_starter_is_not_a_jack():
    plays, n = rows()
    block = hand.buffer(S)
    got = hand.sequence(False, plays, 0, np.array([2, 2, 2], dtype=np.int64), block)
    assert got == 3, 'only the three shows'


def test_nobody_crosses_and_everything_is_counted():
    got = resolved(False, [(hand.PONE, 3, awards.RUN)], [4, 6, 8], 10, 20)
    assert got == dict(pone=10 + 3 + 4, dealer=20 + 6 + 8, winner=awards.NOBODY, stopped=4)


def test_the_pone_shows_before_the_dealer_and_that_decides_it():
    """
    Both would cross, and the pone counts first, so the pone wins with the dealer's show unpaid.

    Summing everything gives the pone 121 and the dealer 125; the order gives the pone the game.
    """
    got = resolved(False, [], [8, 10, 6], 113, 109)
    assert got['winner'] == hand.PONE
    assert got['pone'] == 121
    assert got['dealer'] == 109, 'the dealer never counted'
    assert got['stopped'] == 0, 'on the pone show, the first row'


def test_the_same_hand_the_other_way_round():
    """Shift the board so the dealer crosses on its own show, which is the row after the pone's."""
    got = resolved(False, [], [4, 10, 6], 113, 115)
    assert got['winner'] == hand.DEALER
    assert got['pone'] == 117, 'the pone counted and did not reach'
    assert got['dealer'] == 125
    assert got['stopped'] == 1


def test_heels_alone_can_end_a_hand_before_the_play():
    got = resolved(True, [(hand.PONE, 9, awards.RUN)], [20, 20, 20], 0, 119)
    assert got['winner'] == hand.DEALER
    assert got['stopped'] == 0, 'the heels is the first row and the dealer was two short'
    assert got['pone'] == 0, 'the play never happened'


def test_a_peg_ends_it_mid_play_and_later_pegs_are_discarded():
    got = resolved(False, [(hand.PONE, 2, awards.FIFTEEN_MADE),
                           (hand.PONE, 6, awards.PAIR),
                           (hand.DEALER, 1, awards.GO)], [30, 30, 30], 115, 118)
    assert got['winner'] == hand.PONE
    assert got['stopped'] == 1, 'the pair took the pone past the target'
    assert got['pone'] == 123
    assert got['dealer'] == 118, 'the go after it is discarded'


def test_walking_past_a_crossing_changes_nothing():
    """A solver may hand over the whole sequence; the answer matches stopping at the crossing."""
    full = resolved(False, [(hand.PONE, 2, awards.FIFTEEN_MADE),
                            (hand.DEALER, 9, awards.RUN)], [10, 10, 10], 119, 100)
    assert full['winner'] == hand.PONE and full['stopped'] == 0
    assert full['dealer'] == 100, 'nothing after the crossing was applied'


def test_a_need_per_seat_agrees_with_the_oracle_written_out_longhand():
    """
    **The generalisation, against the one reference that does not share it** (§4.3l).

    `walk` used to take one target and now takes a need per seat, because a window is built
    without a board: `paid` counts from zero and the board enters as a shift of the objective's
    indices, which shifts the two seats by different amounts (§4.3b). One number is right at a
    board of `(0, 0)` and at no other.

    It is also now the **only** statement of the stopping rule on the model's side -- the packed
    walk, the tail's award block and the readable model all call it -- so a mistake in it is a
    mistake everywhere at once, and `oracle.walked_in_order` is what is left to catch it. §4.5
    rule 3 keeps the oracle from importing any of this, which is what makes the comparison worth
    making.

    Asymmetric needs are the case a single target cannot express, and the case where a seat that
    is further behind in points can still be the one that goes out first.
    """
    rng = np.random.default_rng(17)
    out = np.zeros(hand.OUT_SLOTS, dtype=np.int64)
    split, checked = 0, 0
    for _ in range(400):
        n = int(rng.integers(1, 7))
        block = np.zeros((n, 3), dtype=np.int64)
        longhand = []
        for i in range(n):
            seat, points = int(rng.integers(0, 2)), int(rng.integers(0, 9))
            block[i] = (seat, points, awards.LAST_CARD)
            longhand.append((seat, points))
        board = (int(rng.integers(0, 14)), int(rng.integers(0, 14)))
        needs = (int(rng.integers(1, 18)), int(rng.integers(1, 18)))

        hand.walk(block, n, board[0], board[1], needs[0], needs[1], out)
        want = exact.walked_in_order(longhand, board, S, needs)
        assert int(out[hand.FINAL_PONE]) == want['pone']
        assert int(out[hand.FINAL_DEALER]) == want['dealer']
        got = int(out[hand.WINNER])
        assert (-1 if got == awards.NOBODY else got) == want['winner']
        if want['winner'] >= 0:
            assert int(out[hand.STOPPED]) == want['stopped']
        if needs[0] != needs[1]:
            split += 1
        checked += 1
    assert checked == 400 and split > 200, 'and the two needs really did differ'


def test_which_seat_goes_out_can_turn_on_the_needs_rather_than_the_points():
    """
    Why a pair of needs is not a convenience: the seat with fewer points can be the one out.

    The dealer here is four points behind and one point from what it needs, which is what a board
    does -- it is nearer the target, not further ahead in the hand. A walk holding one threshold
    cannot express that, and would hand the hand to the pone.
    """
    block, n = rows((hand.PONE, 3, awards.LAST_CARD), (hand.DEALER, 1, awards.LAST_CARD))
    out = np.zeros(hand.OUT_SLOTS, dtype=np.int64)
    hand.walk(block, n, 0, 0, 20, 1, out)
    assert int(out[hand.WINNER]) == hand.DEALER
    assert int(out[hand.FINAL_PONE]) == 3 and int(out[hand.FINAL_DEALER]) == 1
    assert exact.walked_in_order([(0, 3), (1, 1)], (0, 0), S, (20, 1))['winner'] == 1

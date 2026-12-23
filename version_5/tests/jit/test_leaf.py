"""
The order-aware leaf (DESIGN.md §5.6, §6.4).

M7 is accepted on one property: **it resolves crossings exactly, including double crossings.** The
oracle for that is walking §5.3's sequence award by award, which is what `jit.hand.walk` does and
what a driver actually does -- so every test here compares the leaf's `O(1)` answer against the walk,
over every board the sequence could be played from.

That comparison is the whole point. The leaf exists so the induction does not re-walk a sequence per
board (§5.7); it is only worth having if the two agree everywhere, and "everywhere" is small enough
to enumerate exhaustively at the sizes that matter.

**Double crossings are the case with teeth**, and they are constructed deliberately rather than
waited for: two sequences with identical totals and different winners are the counterexample §5.6 is
built around, and a totals-only leaf passes every other test here.
"""
import itertools

import numpy as np
import pytest

from version_5.src.game import driver
from version_5.src.jit import hand as kernel
from version_5.src.jit import leaf
from version_5.src.jit.hand import DEALER, NOBODY, PONE
from version_5.src.rules.seats import Player, slot_of
from version_5.src.rules.size import MINI, STANDARD, Size


def as_sequence(awards):
    """`[(seat_slot, points)]` as the array the kernels take."""
    seq = np.zeros((max(len(awards), 1), 3), dtype=np.int64)
    for i, (seat, points) in enumerate(awards):
        seq[i, 0] = seat
        seq[i, 1] = points
    return seq, len(awards)


def by_walking(seq, n, pone_at, dealer_at, target):
    """
    The oracle: apply the sequence to a board, award by award, and stop at the crossing.

    Returns `(winner, successor)` where `successor` is the board the hand leads to, or `None` once
    somebody has crossed -- because a decided hand has no successor, it has a value (§5.6).
    """
    scores = np.array([pone_at, dealer_at], dtype=np.int64)
    _, winner = kernel.walk(scores, seq, n, target)
    if int(winner) != NOBODY:
        return int(winner), None
    return NOBODY, (int(scores[PONE]), int(scores[DEALER]))


def by_leaf(seq, n, pone_at, dealer_at, target, ladder):
    """The leaf: compile once, then answer this board with a subtract and a compare."""
    points_pone, points_dealer = leaf.compile_leaf(seq, n, ladder)
    need_pone, need_dealer = target - pone_at, target - dealer_at
    winner = int(leaf.crossed_first(points_pone, points_dealer, ladder, need_pone, need_dealer))
    if winner != NOBODY:
        return winner, None
    return NOBODY, (pone_at + int(points_pone), dealer_at + int(points_dealer))


def agree_everywhere(awards, target=20, ladder=None):
    """Compare the two over **every** live board at this target. Returns how many boards crossed."""
    seq, n = as_sequence(awards)
    ladder = np.zeros(400, dtype=np.int64) if ladder is None else ladder
    crossings = 0
    for pone_at in range(target):
        for dealer_at in range(target):
            walked = by_walking(seq, n, pone_at, dealer_at, target)
            leafed = by_leaf(seq, n, pone_at, dealer_at, target, ladder)
            assert walked == leafed, (
                f'board ({pone_at}, {dealer_at}) target {target}: walking gave {walked} and the '
                f'leaf gave {leafed} for {awards}')
            crossings += walked[0] != NOBODY
    return crossings


# --- the case §5.6 is built around ----------------------------------------------------------------

def test_identical_totals_with_different_winners():
    """
    The counterexample a totals-only leaf cannot represent. Both sequences award the pone 4 and the
    dealer 4; the winner differs purely by who got there first, and version_5's leaf has to see it.
    """
    board, target = 17, 20                      # both need 3, and both would get it
    pone_first = [(PONE, 4), (DEALER, 4)]
    dealer_first = [(DEALER, 4), (PONE, 4)]

    ladder = np.zeros(64, dtype=np.int64)
    assert by_leaf(*as_sequence(pone_first), board, board, target, ladder)[0] == PONE
    assert by_leaf(*as_sequence(dealer_first), board, board, target, ladder)[0] == DEALER

    # and the totals really are identical, which is what makes it the right counterexample
    assert leaf.compile_leaf(*as_sequence(pone_first), ladder) == \
           leaf.compile_leaf(*as_sequence(dealer_first), ladder) == (4, 4)


def test_a_double_crossing_is_resolved_the_same_way_by_both(ladder=None):
    """Every board where both seats could cross, against the walk."""
    awards = [(PONE, 2), (DEALER, 3), (PONE, 3), (DEALER, 2), (PONE, 1)]
    crossings = agree_everywhere(awards, target=12)
    assert crossings > 0, 'the fixture must actually produce crossings or it tests nothing'


def test_heels_ordering_is_what_version_4_got_wrong():
    """
    §5.6 names heels as the clearest instance: version_4 placed it at the boundary instead of at
    §5.3's event 2. Here it is the first award, so it can win a hand the play would otherwise win.
    """
    target, board = 20, 19
    with_heels = [(DEALER, kernel.PER_HEELS), (PONE, 5)]
    without = [(PONE, 5), (DEALER, kernel.PER_HEELS)]
    ladder = np.zeros(64, dtype=np.int64)
    assert by_leaf(*as_sequence(with_heels), board, board, target, ladder)[0] == DEALER
    assert by_leaf(*as_sequence(without), board, board, target, ladder)[0] == PONE


# --- exhaustive agreement --------------------------------------------------------------------------

@pytest.mark.parametrize('awards', [
    [],
    [(PONE, 1)],
    [(DEALER, 1)],
    [(PONE, 2), (DEALER, 2)],
    [(DEALER, 2), (PONE, 2)],
    [(PONE, 1), (PONE, 1), (PONE, 1), (DEALER, 8)],
    [(DEALER, 8), (PONE, 1), (PONE, 1), (PONE, 1)],
    [(PONE, 12), (DEALER, 12)],
    [(DEALER, 2), (PONE, 3), (DEALER, 4), (PONE, 5), (DEALER, 6)],
])
def test_the_leaf_and_the_walk_agree_on_every_board(awards):
    agree_everywhere(awards, target=16)


def test_every_short_sequence_agrees_on_every_board():
    """
    Exhaustive over sequences as well as boards: every arrangement of up to four awards drawn from
    a small set of sizes, against every board of a small target. That is the sense in which this is
    checked rather than sampled.
    """
    ladder = np.zeros(64, dtype=np.int64)
    sizes = (1, 2, 5)
    for length in range(1, 5):
        for awards in itertools.product([(PONE, p) for p in sizes] +
                                        [(DEALER, p) for p in sizes], repeat=length):
            agree_everywhere(list(awards), target=8, ladder=ladder)


# --- what each seat took ---------------------------------------------------------------------------

def test_a_decided_hand_has_a_value_rather_than_a_successor():
    """
    §5.6: `W(S') = 1` when the hero has crossed and `0` when the villain has, so the margin is not
    part of the value. The leaf therefore reports *who* and stops -- see `leaf.REPORTS_MARGIN` for
    why carrying the overshoot would cost a second array and buy nothing.
    """
    awards = [(PONE, 2), (DEALER, 9), (PONE, 9)]
    seq, n = as_sequence(awards)
    ladder = np.zeros(64, dtype=np.int64)
    # the pone needs ten and the dealer two, so the dealer crosses on the second award even though
    # the pone's nine would have been more than enough had it arrived first
    winner, successor = by_leaf(seq, n, 0, 8, 10, ladder)
    assert winner == DEALER
    assert successor is None, 'a decided hand has a value rather than a successor (§5.6)'
    assert by_walking(seq, n, 0, 8, 10) == (winner, successor)


def test_nobody_crossing_leaves_the_full_totals():
    awards = [(PONE, 3), (DEALER, 4)]
    seq, n = as_sequence(awards)
    ladder = np.zeros(64, dtype=np.int64)
    assert by_leaf(seq, n, 0, 0, 121, ladder) == (NOBODY, (3, 4))
    assert by_walking(seq, n, 0, 0, 121) == (NOBODY, (3, 4))


# --- real hands ------------------------------------------------------------------------------------

class Simple:
    def discard(self, state):
        return state.held[-2:]

    def choose(self, state):
        return state.legal[0]


def real_sequences(size, games=6):
    """Award sequences from games actually played, so the fixtures are not all hand-written."""
    out = []
    for seed in range(games):
        record = driver.play_game({p: Simple() for p in Player}, size=size, seed=seed)
        for got in record.hands:
            out.append([(slot_of(award.seat), award.points) for award in got.awards])
    return out


@pytest.mark.parametrize('size', [MINI, Size(ranks=6, suits=3, dealt=4, kept=2, target=15,
                                             jack=None)],
                         ids=['mini', 'tiny'])
def test_real_hands_at_mini_sizes_agree_on_every_board(size):
    """
    M7's acceptance, at the sizes §7.2 says are the ones actually checkable. Every hand from real
    games, against every board of that game's target.
    """
    ladder = leaf.ladder_for(size)
    checked = crossings = 0
    for awards in real_sequences(size):
        crossings += agree_everywhere(awards, target=size.target, ladder=ladder)
        checked += 1
    assert checked > 10, 'the fixture produced too few hands to be a test'
    assert crossings > 0, 'no board crossed, so the crossing logic was never exercised'


def test_real_standard_hands_agree_near_the_target():
    """
    §5.6: order is a near-target concern, so the standard size is checked where it bites rather than
    over all 14,641 boards.
    """
    ladder = leaf.ladder_for(STANDARD)
    target = STANDARD.target
    crossings = 0
    for awards in real_sequences(STANDARD, games=4):
        seq, n = as_sequence(awards)
        for pone_at in range(target - 30, target):
            for dealer_at in range(target - 30, target):
                walked = by_walking(seq, n, pone_at, dealer_at, target)
                leafed = by_leaf(seq, n, pone_at, dealer_at, target, ladder)
                assert walked == leafed, (pone_at, dealer_at, awards)
                crossings += walked[0] != NOBODY
    assert crossings > 0


# --- the reach, which §6.4 says version_4 settled by accident ---------------------------------------

def test_the_ladder_reaches_as_far_as_any_real_hand_scores():
    """
    §6.4's first open question. version_4 stored ordering for a fixed four-ply horizon with a
    sentinel for "never" and still fell back beyond it; here the ladder is indexed by *points* and
    built per hand, so there is no horizon to exceed -- but the buffer still has to be big enough.
    """
    for size in (STANDARD, MINI):
        ladder = leaf.ladder_for(size)
        largest = 0
        for awards in real_sequences(size, games=8):
            seq, n = as_sequence(awards)
            points_pone, points_dealer = leaf.compile_leaf(seq, n, ladder)
            largest = max(largest, int(points_pone), int(points_dealer))
        assert largest <= leaf.reach(size), \
            f'scored {largest} against a reach of {leaf.reach(size)}'


def test_the_reach_is_structural_rather_than_observed():
    """
    §7.7: version_4 quoted a smallest *observed* hand as a bound and §7.7 records that as a warrant
    failure. This bound comes from the rules' limits, so it must exceed anything observable by a
    margin rather than sit at it.
    """
    assert leaf.reach(STANDARD) > 100, 'a bound that tight would be a sampled one'
    assert leaf.reach(MINI) < leaf.reach(STANDARD), 'and it must move with the size'


def test_a_ladder_entry_is_the_opponents_total_at_that_moment():
    """The representation itself, stated as a test so the invariant is not only in prose."""
    ladder = np.zeros(64, dtype=np.int64)
    seq, n = as_sequence([(DEALER, 3), (PONE, 2), (DEALER, 4), (PONE, 1)])
    points_pone, points_dealer = leaf.compile_leaf(seq, n, ladder)
    assert (points_pone, points_dealer) == (3, 7)
    assert ladder[0] == 0
    assert ladder[1] == 3 and ladder[2] == 3, 'the pone reached 1 and 2 while the dealer held 3'
    assert ladder[3] == 7, 'and reached 3 after the dealer had 7'

"""
The transcribed pegging rules against the real ones.

`tail.py` writes out the go, the thirty-one reset and last card rather than calling
`rules/pegging.py` for them — the scorers are borrowed, the control flow is not. §7.4 permits that
only if something checks it, so every hand here is dealt by `version_4`'s generator, played once
through its compiled kernel and once through `tail.replay` on the same cards, and the two must award
the same points to the same seats.

This is the test the 120-120 prototype earned before anything was built on it, and the reason to
insist on it is concrete: the "one seat is stuck, the other plays on" branch was wrong when first
written, and no aggregate would have shown it.
"""
import numpy as np
import pytest

from prototype.pegging_head import tail
from version_4.src.jit.dealing import seed as seed_compiled
from version_4.src.lattice.empirical import rebuild
from version_4.src.pegging import kernel
from version_4.src.rules.cards import DEALT
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram.estimate import machinery
from version_4.src.score_histogram.generate import (DECK_SIZE, KEPT, PART_PEG, PARTS_SIZE,
                                                    RECORD_PLAYS, RECORD_SIZE, play_one)

HANDS = 3_000


@pytest.fixture(scope='module')
def dealt():
    """Hands from `version_4`, with the cards laid and the pegging points it awarded."""
    parts = machinery()
    deck = np.arange(DECK_SIZE).astype(np.int64)
    six = np.empty(DEALT, np.int64)
    keep = np.empty((2, KEPT), np.int64)
    crib = np.empty(KEPT, np.int64)
    ranks = np.empty((2, KEPT), np.int64)
    left = np.empty(2, np.int64)
    flush = np.empty(2, np.int64)
    thrown = np.empty((2, 2), np.int64)
    record = np.empty(RECORD_SIZE, np.int64)
    pieces = np.empty(PARTS_SIZE, np.int64)
    buffers = [np.empty(kernel.MAX_DECISIONS, np.int64) for _ in range(5)]

    out = []
    seed_compiled(29)
    for _ in range(HANDS):
        _, _, laid = play_one(
            deck, parts['node_of'], parts['rotation_of'], parts['rotations'], parts['throw_cdf'],
            parts['throws'], parts['choose_six'], parts['choose_four'], parts['show_hand'],
            parts['show_crib'], parts['jack_low'], parts['keep_index'], parts['throw_class'],
            parts['table'].keys, parts['table'].values, parts['table'].counts, 1e-9,
            six, keep, ranks, crib, left, flush, thrown, *buffers, record, pieces)
        deal, discard, _ = rebuild(record, laid)
        keeps = {}
        for seat, hand in ((Seat.PONE, deal.pone), (Seat.DEALER, deal.dealer)):
            gone = discard(seat, hand)
            keeps[seat] = tuple(sorted(c.order for c in hand if c not in gone))
        out.append((keeps[Seat.PONE], keeps[Seat.DEALER],
                    [int(r) for r in record[RECORD_PLAYS:RECORD_PLAYS + laid]],
                    (int(pieces[PART_PEG]), int(pieces[PART_PEG + 1]))))
    return out


def test_it_awards_the_same_pegging_points(dealt):
    """
    Same cards, same order, same points — hand for hand.

    The record holds every lay, forced ones included, while `replay` only asks where there is a
    choice — so the chooser indexes on `history`, which counts every card laid.
    """
    for pone, dealer, plays, expected in dealt:
        # the record holds every lay, forced ones included, and `history` counts the same way —
        # `series` cannot, because it resets at thirty-one
        def recorded(seat, hand, series, count, history, _plays=plays):
            return _plays[len(history)]

        got = tail.replay(pone, dealer, recorded)
        assert got == expected, f'{pone} vs {dealer}: {got} != {expected}'


def test_every_hand_terminates(dealt):
    """Eight cards go down, or somebody could not lay — either way the loop must end."""
    for pone, dealer, _, _ in dealt[:500]:
        got = tail.replay(pone, dealer, lambda s, h, se, c, hist: min(tail.playable(h, c)))
        assert sum(got) > 0                       # a hand always pays at least the last card


def test_a_go_is_paid_to_whoever_laid_last():
    """Four tens each: the count jams at thirty and the go falls to the last to lay."""
    got = tail.replay((9, 9, 9, 9), (9, 9, 9, 9), lambda s, h, se, c, hist: 9)
    assert sum(got) >= 2                          # two series, each closing with a go


def test_thirty_one_pays_two_and_resets():
    """Reaching thirty-one exactly pays two *instead* of the go (§3.7), and starts a new series."""
    assert tail.lay_points((9, 9, 9), 0) == 2     # 10+10+10+A = 31
    assert tail.lay_points((9, 9), 0) == 0        # 21, nothing


def test_the_expected_value_agrees_with_a_forced_line():
    """
    Where nobody has a choice the policy cannot matter, so the expectation must equal what the hand
    actually pays — the one place `expected` and `replay` are directly comparable.
    """
    def only(seat, hand, series, count, opp_left, flush, said_go):
        return tail.playable(hand, count), (1.0,)

    for mine, theirs in (((0,), (0,)), ((9,), (9,)), ((4,), (9,))):
        played = tail.replay(mine, theirs, lambda s, h, se, c, hist: min(tail.playable(h, c)))
        value = tail.expected(mine, theirs, only)
        assert value == pytest.approx(played[0] - played[1])


def test_a_go_makes_it_to_the_key():
    """
    `said_go` is history, not inspection (§9.1). Once a seat has been unable to lay, the fact is
    public and the other seat's key must carry it — a policy that could not see it would be reading
    a different information set than the one it was trained on.
    """
    seen = []

    def watching(seat, hand, series, count, opp_left, flush, said_go):
        seen.append(said_go)
        return tail.playable(hand, count), (1.0,) * len(tail.playable(hand, count))

    # the pone runs out first and the dealer plays on: the pone declines, and the dealer's key
    # must carry it. A case where *both* are stuck is the other branch and pays the go instead.
    tail.expected((9,), (0, 0), watching)
    assert any(seen), 'no information set ever saw said_go set'

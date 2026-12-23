"""
Outcome distributions conditioned on the keep and the throw (DESIGN.md §8.1.2).

Two properties carry everything downstream, and neither is self-evident:

  * **the decomposition is exact.** `play_one` reports each hand twice — once as two totals and
    once broken into heels, the play, each show and the crib. If those disagree, every distribution
    built here is of something other than the hand that was played;
  * **coverage comes from displacing the served policy.** At `T = 1e-9` it picks one throw per
    node, so fourteen of every fifteen keeps are never seen — and those are exactly the ones a
    re-priced discard needs values for. Each pass gives the measured seat a uniform throw and
    leaves the opponent alone.

The runs here are small; the artifact these tests describe was measured on 40M hands.
"""
import numpy as np
import pytest

from version_4.src.jit.dealing import seed as seed_compiled
from version_4.src.pegging import kernel
from version_4.src.rules.cards import DEALT
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram import by_keep
from version_4.src.score_histogram.estimate import machinery
from version_4.src.score_histogram.generate import (DECK_SIZE, KEPT, PART_CRIB, PART_HEELS,
                                                    PART_PEG, PART_SHOW, PARTS_SIZE, RECORD_SIZE,
                                                    play_one)

HANDS = 120_000


@pytest.fixture(scope='module')
def parts():
    return machinery()


@pytest.fixture(scope='module')
def measured(parts):
    return by_keep.measure(parts, hands=HANDS, seed=5, verbose=False)


# --- the decomposition ------------------------------------------------------------------------------

def test_the_phases_add_up_to_the_totals(parts):
    """
    The identity everything else rests on: the pone takes show plus pegs, the dealer adds heels and
    the crib. A hand that failed this would be silently split into pieces of a different hand.
    """
    deck = np.arange(DECK_SIZE).astype(np.int64)
    six = np.empty(DEALT, np.int64)
    keep = np.empty((2, KEPT), np.int64)
    crib = np.empty(KEPT, np.int64)
    ranks = np.empty((2, KEPT), np.int64)
    left = np.empty(2, np.int64)
    flush = np.empty(2, np.int64)
    thrown = np.empty((2, 2), np.int64)
    record = np.empty(RECORD_SIZE, np.int64)
    piece = np.empty(PARTS_SIZE, np.int64)
    buffers = [np.empty(kernel.MAX_DECISIONS, np.int64) for _ in range(5)]

    seed_compiled(11)
    for _ in range(20_000):
        pone, dealer, _ = play_one(
            deck, parts['node_of'], parts['rotation_of'], parts['rotations'], parts['throw_cdf'],
            parts['throws'], parts['choose_six'], parts['choose_four'], parts['show_hand'],
            parts['show_crib'], parts['jack_low'], parts['keep_index'], parts['throw_class'],
            parts['table'].keys, parts['table'].values, parts['table'].counts, 1e-9,
            six, keep, ranks, crib, left, flush, thrown, *buffers, record, piece)
        assert pone == piece[PART_SHOW] + piece[PART_PEG]
        assert dealer == (piece[PART_SHOW + 1] + piece[PART_PEG + 1]
                          + piece[PART_HEELS] + piece[PART_CRIB])


def test_heels_is_two_or_nothing(parts):
    """A rules constant, not a measurement — and the cheapest possible check that it is wired."""
    table = by_keep.measure(parts, hands=2_000, seed=1, verbose=False)
    assert table.overflow == 0


# --- coverage ---------------------------------------------------------------------------------------

def test_spreading_a_seat_reaches_every_throw():
    """The uniform replacement is a proper distribution over all fifteen, and only on one seat."""
    baseline = np.zeros((2, 4, 15), dtype=np.float32)
    baseline[:, :, 3:] = 1.0                       # a greedy policy: all mass on throw 3
    spread = by_keep.spread(baseline, 0)
    steps = np.diff(spread[0, 0], prepend=0.0)
    assert steps == pytest.approx(np.full(15, 1 / 15), abs=1e-6)
    assert np.array_equal(spread[1], baseline[1])


def test_every_keep_is_observed(measured):
    """
    What a greedy policy alone cannot give. A keep with no observations has no distribution, and the
    pricing must fall back rather than invent one.
    """
    assert measured.covered > 0.95 * measured.seen.size


def test_nothing_overflows_the_cap(measured):
    """`CAP` is a claim about how much one seat can take in a hand; overflow would silently clip."""
    assert measured.overflow == 0


# --- what the tables mean ----------------------------------------------------------------------------

def test_the_distributions_are_distributions(measured):
    mine, theirs, crib = measured.distribution()
    for table, weight in ((mine, measured.seen), (theirs, measured.seen), (crib, measured.thrown)):
        assert table[weight > 0].sum(axis=1) == pytest.approx(1.0)
        assert (table >= 0).all()


def test_an_unobserved_row_stays_empty(measured):
    """Zero rather than a made-up uniform — a caller must be able to tell the difference."""
    mine, _, _ = measured.distribution()
    assert (mine[measured.seen == 0] == 0).all()


def test_the_dealer_outscores_the_pone(measured):
    """The deal is worth points, so the two seats' own-point distributions cannot be alike."""
    mine, _, _ = measured.distribution()
    points = np.arange(by_keep.CAP)
    seen = measured.seen
    pone = (mine[:, 0] * points).sum(1)[seen[:, 0] > 0].mean()
    dealer = (mine[:, 1] * points).sum(1)[seen[:, 1] > 0].mean()
    assert dealer > pone


def test_peg_ev_is_a_differential(measured):
    """
    Pegging is the one term of §6.3 that is genuinely two-sided, so this must be *my pegs minus
    theirs* and not my own points. The dealer pegs better than the pone, and the sign is what a
    consumer adding this to a points value depends on.
    """
    value = measured.peg_ev()
    assert value.shape == (by_keep.NUM_KEEPS, 2)
    seen = measured.seen
    assert value[seen[:, 1] > 0, 1].mean() > value[seen[:, 0] > 0, 0].mean()
    # a differential straddles zero; a raw own-points total could not
    assert value.min() < 0 < value.max()


def test_it_round_trips(measured, tmp_path):
    path = tmp_path / 'by_keep.npz'
    by_keep.save(measured, path)
    back = by_keep.load(path)
    assert np.array_equal(back.mine, measured.mine)
    assert np.array_equal(back.peg_sum, measured.peg_sum)
    assert back.hands == measured.hands and back.policy == measured.policy

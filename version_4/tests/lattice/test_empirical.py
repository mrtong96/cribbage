"""
The hybrid generator, and the replay that makes it exact (DESIGN.md §7.4, §8.4).

`empirical.sample` plays hands with the compiled generator and falls back to `rules/hand.py` only
when both players would pass 121 — the one case where the order of the awards decides the game.
That is only sound if the fallback replays the *same* hand. It cannot do so from a seed: the two
paths draw from different generators and consume randomness at different points, so a seed
reproduces nothing across them. It replays the recorded **decisions** instead (§7.3.4).

So the load-bearing test is not that the two paths agree on a distribution, but that they agree
**hand for hand**: given the cards, the throws and the lays that the compiled path recorded, the
engine must produce the same two scores. Where it cannot cross, the totals must match exactly.
"""
import numpy as np
import pytest

from version_4.src.jit.dealing import seed as seed_compiled
from version_4.src.lattice.empirical import replay, sample
from version_4.src.pegging import kernel
from version_4.src.rules.cards import DEALT
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram.estimate import machinery
from version_4.src.score_histogram.generate import (DECK_SIZE, KEPT, PARTS_SIZE, RECORD_SIZE, play_one)

HANDS = 400


@pytest.fixture(scope='module')
def parts():
    return machinery()


def hands(parts, count, seed=0):
    """Play `count` hands the compiled way, yielding each result beside its decision record."""
    deck = np.arange(DECK_SIZE).astype(np.int64)
    six = np.empty(DEALT, np.int64)
    keep = np.empty((2, KEPT), np.int64)
    crib = np.empty(KEPT, np.int64)
    ranks = np.empty((2, KEPT), np.int64)
    left = np.empty(2, np.int64)
    flush = np.empty(2, np.int64)
    thrown = np.empty((2, 2), np.int64)
    record = np.empty(RECORD_SIZE, np.int64)
    hand_parts = np.empty(PARTS_SIZE, np.int64)
    buffers = [np.empty(kernel.MAX_DECISIONS, np.int64) for _ in range(5)]

    seed_compiled(seed)
    for _ in range(count):
        pone, dealer, laid = play_one(
            deck, parts['node_of'], parts['rotation_of'], parts['rotations'],
            parts['throw_cdf'], parts['throws'], parts['choose_six'], parts['choose_four'],
            parts['show_hand'], parts['show_crib'], parts['jack_low'],
            parts['keep_index'], parts['throw_class'],
            parts['table'].keys, parts['table'].values, parts['table'].counts,
            1e-9, six, keep, ranks, crib, left, flush, thrown, *buffers, record, hand_parts)
        yield pone, dealer, laid, record.copy()


# --- the load-bearing one ------------------------------------------------------------------------

def test_the_replay_reproduces_the_compiled_hand(parts):
    """
    Every hand, from level scores where nothing can cross: same cards, same decisions, same score.

    This is what licenses the hybrid. If it fails, the fallback is resolving a *different* hand
    than the one it was asked about, and every ambiguous state in the run is wrong.
    """
    for pone, dealer, laid, record in hands(parts, HANDS):
        gained = replay(record, laid, {Seat.PONE: 0, Seat.DEALER: 0}).gained
        assert gained[Seat.PONE] == pone
        assert gained[Seat.DEALER] == dealer


def test_the_replay_stops_at_the_target(parts):
    """
    Started one point short, the hand must stop — and stop *below* what it scored at level.

    The whole reason the fallback exists: `play_one` returns what a hand would score if nobody
    crossed, and near the target that is not what a game awards.
    """
    stopped = 0
    for pone, dealer, laid, record in hands(parts, HANDS):
        if pone < 2 and dealer < 2:
            continue
        before = {Seat.PONE: TARGET - 1, Seat.DEALER: TARGET - 1}
        result = replay(record, laid, before)
        assert result.winner is not None
        assert result.gained[Seat.PONE] <= pone and result.gained[Seat.DEALER] <= dealer
        stopped += 1
    assert stopped > HANDS // 2


def test_only_one_player_can_cross(parts):
    """The rules stop at the first award over the line, so a hand has at most one winner."""
    for _, _, laid, record in hands(parts, 100):
        before = {Seat.PONE: TARGET - 1, Seat.DEALER: TARGET - 1}
        result = replay(record, laid, before)
        crossed = [seat for seat in Seat if result.scores[seat] >= TARGET]
        assert len(crossed) == 1 and crossed[0] is result.winner


# --- what the sampler produces --------------------------------------------------------------------

@pytest.fixture(scope='module')
def measured(parts):
    return sample(parts, games=200_000, seed=7, verbose=False)


def test_every_game_starts_at_nil_nil(measured):
    """
    Both opening states carry every game. Who deals game one alternates, so each is the hero's own
    view in half the games — and the villain's view in the other half.
    """
    dealt, pone = (measured.at(0, 0, seat)[1] for seat in (Seat.DEALER, Seat.PONE))
    assert dealt == measured.games and pone == measured.games


def test_wins_never_exceed_visits(measured):
    assert (measured.wins <= measured.visits).all()
    assert (measured.wins >= 0).all()


def test_the_dealer_holds_the_opening_edge(measured):
    """
    First deal is worth a few points of win rate, which is the one number a reader can sanity-check
    against the literature. Loose bounds: this is 3,000 games, not a claim about the true value.
    """
    dealer, _ = measured.at(0, 0, Seat.DEALER)
    pone, _ = measured.at(0, 0, Seat.PONE)
    assert 0.52 < dealer < 0.62
    assert dealer + pone == pytest.approx(1.0, abs=0.03)


def test_the_zero_sum_identity_is_exact(measured):
    """
    `W(a, b, seat) + W(b, a, other) == 1` (§4.4), to the last bit.

    Recording each boundary from both chairs makes this **structural**, not evidential: a seat/role
    confusion would be applied identically to both entries and would survive this test untouched.
    What it guards is that the both-chair construction is actually happening — drop it and the
    mirror goes empty. The check that a seat swap cannot survive is the dealer edge below.
    """
    rate, visits = measured.win_rate, measured.visits
    # slot order is (PONE, DEALER), so reversing the last axis is `other(seat)`
    flip = lambda array: np.transpose(array, (1, 0, 2))[:, :, ::-1]

    assert np.array_equal(visits, flip(visits))
    seen = visits > 0
    assert seen.sum() > 10_000
    assert np.abs(rate[seen] + flip(rate)[seen] - 1.0).max() < 1e-12


def test_the_dealer_edge_survives_the_whole_board(measured):
    """
    Holding the deal is worth win rate at every score, and *this* is what a seat swap would invert.

    Asserted where both seats at a score pair were seen often enough to separate — the edge is a
    few points of probability, so a state seen twenty times cannot show it.
    """
    rate, visits = measured.win_rate, measured.visits
    solid = (visits[:, :, 0] >= 400) & (visits[:, :, 1] >= 400)
    assert solid.sum() > 300
    edge = rate[:, :, 1][solid] - rate[:, :, 0][solid]
    assert edge.mean() > 0.08
    assert (edge > 0).mean() > 0.98


def test_mass_is_a_distribution(measured):
    assert measured.mass.sum() == pytest.approx(1.0)


def test_the_run_is_reproducible(parts):
    """Same seed, same counts — §7.3.4, and what makes a disagreement with the sweep meaningful."""
    again = sample(parts, games=300, seed=11, verbose=False)
    twice = sample(parts, games=300, seed=11, verbose=False)
    assert np.array_equal(again.visits, twice.visits)
    assert np.array_equal(again.wins, twice.wins)

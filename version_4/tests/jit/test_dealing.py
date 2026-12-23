"""
Dealing and drawing a discard (DESIGN.md §10.1, §10.1.1).

Two properties carry the weight, and both are things §10.1.1 records getting wrong once.

**Cards come off one deck.** The earlier sampler drew each seat's keep independently from stage 1's
marginals and rejected infeasible pairs, which enforces feasibility but not the conditional — a
pone holding no kings sat opposite a dealer averaging 0.52 kings in truth and 0.47 under the
sampler, essentially flat where the truth is graded. `shuffle` makes that structural rather than
corrected.

**A discard is drawn from a distribution.** §2.4 records mixed strategies genuinely existing at a
minority of information sets, so `draw_throw` samples a cumulative table; greedy is the degenerate
case. A version that took an argmax would need rewriting the moment a mixed policy arrived.
"""
import numpy as np
import pytest
from numba import njit

from version_4.src.jit.dealing import draw_throw, shuffle, take
from version_4.src.jit.ranking import binomials

DECK_SIZE = 52


@njit(cache=True)
def deal_many(count, cards, out, seed):
    """Deal `cards` off a fresh deck, `count` times."""
    np.random.seed(seed)
    deck = np.arange(DECK_SIZE).astype(np.int64)
    for row in range(count):
        shuffle(deck, cards)
        for slot in range(cards):
            out[row, slot] = deck[slot]


@njit(cache=True)
def take_many(count, deck_rows, offset, out, size):
    six = np.empty(size, np.int64)
    for row in range(count):
        take(deck_rows[row], offset, six, size)
        for slot in range(size):
            out[row, slot] = six[slot]


@njit(cache=True)
def draw_many(count, six_rows, node_of, cdf, choose, seat, out, seed):
    np.random.seed(seed)
    six = np.empty(6, np.int64)
    for row in range(count):
        for slot in range(6):
            six[slot] = six_rows[row, slot]
        node, throw = draw_throw(six, 6, node_of, cdf, choose, seat)
        out[row, 0] = node
        out[row, 1] = throw


# --- the deal ------------------------------------------------------------------------------------

def test_a_deal_never_repeats_a_card():
    """Thirteen cards off one deck. The old sampler could only approximate this by rejection."""
    out = np.empty((4000, 13), np.int64)
    deal_many(4000, 13, out, 0)
    for row in out:
        assert len(set(row.tolist())) == 13


def test_every_card_stays_in_range():
    out = np.empty((2000, 13), np.int64)
    deal_many(2000, 13, out, 1)
    assert out.min() >= 0 and out.max() < DECK_SIZE


def test_the_deal_is_uniform_over_the_deck():
    """
    A partial Fisher-Yates is exact by construction; a botched one biases toward the low positions
    and would show here as a lopsided histogram.
    """
    out = np.empty((40_000, 6), np.int64)
    deal_many(40_000, 6, out, 2)
    counts = np.bincount(out.ravel(), minlength=DECK_SIZE)
    expected = counts.sum() / DECK_SIZE
    assert abs(counts - expected).max() < 5 * np.sqrt(expected)


def test_a_seed_reproduces_a_deal():
    first = np.empty((500, 13), np.int64)
    second = np.empty((500, 13), np.int64)
    deal_many(500, 13, first, 7)
    deal_many(500, 13, second, 7)
    assert np.array_equal(first, second)


# --- taking a hand out of it -----------------------------------------------------------------------

def test_take_sorts_what_it_copies():
    """Every lookup downstream — the colex rank especially — assumes sortedness."""
    deck = np.array([[40, 3, 21, 7, 33, 1, 50, 12]], np.int64)
    out = np.empty((1, 6), np.int64)
    take_many(1, deck, 0, out, 6)
    assert out[0].tolist() == sorted([40, 3, 21, 7, 33, 1])


def test_take_reads_from_the_offset_it_is_given():
    """The dealer's six begin where the pone's end; an offset error deals one hand twice."""
    deck = np.array([[0, 1, 2, 3, 4, 5, 40, 41, 42, 43, 44, 45]], np.int64)
    out = np.empty((1, 6), np.int64)
    take_many(1, deck, 6, out, 6)
    assert out[0].tolist() == [40, 41, 42, 43, 44, 45]


# --- drawing the throw ------------------------------------------------------------------------------

def fixture(nodes=8, options=15):
    node_of = np.arange(nodes, dtype=np.int32)
    six = np.array([[0, 1, 2, 3, 4, 5]] * 300, dtype=np.int64)
    return node_of, six


def cumulative(weights):
    return np.cumsum(np.asarray(weights, dtype=np.float32), axis=2)


def test_a_greedy_policy_always_draws_its_one_throw():
    """The degenerate case: all the mass on one option, so sampling is deterministic."""
    choose = binomials(52, 6)
    node_of = np.zeros(20_358_520, dtype=np.int32)
    weights = np.zeros((2, 1, 15), dtype=np.float32)
    weights[:, :, 9] = 1.0
    out = np.empty((300, 2), np.int64)
    _, six = fixture()
    draw_many(300, six, node_of, cumulative(weights), choose, 0, out, 0)
    assert set(out[:, 1].tolist()) == {9}


def test_a_mixed_policy_draws_more_than_one_throw():
    """
    §2.4's mixed strategies, supported natively rather than as a later change.
    """
    choose = binomials(52, 6)
    node_of = np.zeros(20_358_520, dtype=np.int32)
    weights = np.full((2, 1, 15), 1 / 15, dtype=np.float32)
    out = np.empty((300, 2), np.int64)
    _, six = fixture()
    draw_many(300, six, node_of, cumulative(weights), choose, 0, out, 0)
    assert len(set(out[:, 1].tolist())) > 8


def test_the_draw_follows_the_weights():
    """A two-way split should come out near even, or the cumulative table is being misread."""
    choose = binomials(52, 6)
    node_of = np.zeros(20_358_520, dtype=np.int32)
    weights = np.zeros((2, 1, 15), dtype=np.float32)
    weights[:, :, 2] = 0.5
    weights[:, :, 11] = 0.5
    out = np.empty((4000, 2), np.int64)
    six = np.array([[0, 1, 2, 3, 4, 5]] * 4000, dtype=np.int64)
    draw_many(4000, six, node_of, cumulative(weights), choose, 0, out, 3)
    drawn = out[:, 1]
    assert set(drawn.tolist()) == {2, 11}
    assert abs((drawn == 2).mean() - 0.5) < 0.03


def test_each_seat_reads_its_own_row():
    """A seat index dropped here would give both players the same discard policy."""
    choose = binomials(52, 6)
    node_of = np.zeros(20_358_520, dtype=np.int32)
    weights = np.zeros((2, 1, 15), dtype=np.float32)
    weights[0, :, 1] = 1.0
    weights[1, :, 13] = 1.0
    six = np.array([[0, 1, 2, 3, 4, 5]] * 100, dtype=np.int64)
    out = np.empty((100, 2), np.int64)
    draw_many(100, six, node_of, cumulative(weights), choose, 0, out, 0)
    assert set(out[:, 1].tolist()) == {1}
    draw_many(100, six, node_of, cumulative(weights), choose, 1, out, 0)
    assert set(out[:, 1].tolist()) == {13}

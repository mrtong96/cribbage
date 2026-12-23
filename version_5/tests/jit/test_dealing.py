"""
The compiled dealer and the two samplers beside it (DESIGN.md §3.1, §6.6).

One sampler serves the oracle, the driver and the solver (§6.5), so a fault here is a fault
everywhere and nothing downstream reports it: a biased dealer still deals legal hands, still
accounts for every card, and still replays from its seed. That is what makes this module worth
testing directly rather than through the games that use it.

Two properties carry most of the weight. **A deal is a permutation** -- no card twice, none lost --
which is the invariant `shuffle` can break silently by swapping wrong. And **a zero-width class is
never drawn**, which is the one §6.6 says is lost by storing counts as `float32`: the drawing code
stays correct while the *table* quietly grows classes that can never come up.

Both samplers trade exactness for speed, so what is asserted about their distributions is that the
error is consistent with sampling noise -- not that it is zero.
"""
from math import comb

import numpy as np
import pytest
from numba import njit

from version_5.src.jit import dealing
from version_5.src.rules.size import MINI, STANDARD

TOTAL = comb(52, 6)


# --- jitted harnesses, so a statistical check is not a million dispatcher calls ------------------

@njit(cache=True)
def _tally_draw(cdf, n, out):
    for _ in range(n):
        out[dealing.draw(cdf)] += 1


@njit(cache=True)
def _tally_counts(cdf, n, out):
    for _ in range(n):
        out[dealing.draw_counts(cdf)] += 1


@njit(cache=True)
def _tally_cards(deck, dealt, hands, n, out):
    """How often each card reaches a fixed position -- the dealer's uniformity, seen edge on."""
    for _ in range(n):
        dealing.deal(deck, dealt, hands)
        out[hands[0, 0]] += 1


def chi_square(seen, weights):
    expected = weights / weights.sum() * seen.sum()
    return float(((seen - expected) ** 2 / expected).sum())


def cumulative(weights, dtype):
    return np.cumsum(np.asarray(weights, dtype=np.int64)).astype(dtype)


# --- a deal is a permutation ---------------------------------------------------------------------

@pytest.mark.parametrize('size', [STANDARD, MINI], ids=['standard', 'mini'])
def test_a_deal_never_repeats_or_loses_a_card(size):
    dealing.seed(1)
    deck = dealing.fresh(size)
    hands = np.zeros((2, size.dealt), dtype=np.int64)
    for _ in range(2_000):
        starter = int(dealing.deal(deck, size.dealt, hands))
        cards = [int(c) for c in hands.ravel()] + [starter]
        assert len(set(cards)) == 2 * size.dealt + 1, 'a card was dealt twice'
        assert sorted(int(c) for c in deck) == list(range(size.deck)), 'the deck lost a card'


def test_the_shuffle_permutes_only_the_prefix_it_was_asked_for():
    """
    §6.6's reason for a *partial* Fisher-Yates. The tail is not left untouched -- cards get swapped
    out of it -- but the deck as a whole must still be a permutation, and only `count` cards are
    claimed to be a uniform sample.
    """
    dealing.seed(2)
    deck = dealing.fresh(STANDARD)
    dealing.shuffle(deck, 13)
    assert sorted(int(c) for c in deck) == list(range(52))


def test_every_card_can_reach_a_dealt_position():
    dealing.seed(3)
    deck = dealing.fresh(STANDARD)
    hands = np.zeros((2, 6), dtype=np.int64)
    seen = set()
    for _ in range(5_000):
        dealing.deal(deck, 6, hands)
        seen.update(int(c) for c in hands.ravel())
    assert seen == set(range(52))


def test_the_dealer_is_uniform_to_within_sampling_noise():
    """
    §6.6 trades exactness for speed: the index is a floored float multiply, biased by about `6e-15`.
    What is checked is that nothing *larger* crept in -- a swap that favoured the deck's low end
    would show here and nowhere else.
    """
    dealing.seed(4)
    deck = dealing.fresh(STANDARD)
    hands = np.zeros((2, 6), dtype=np.int64)
    seen = np.zeros(52, dtype=np.int64)
    _tally_cards(deck, 6, hands, 400_000, seen)
    assert chi_square(seen, np.ones(52)) < 110.0, f'51 df, expected near 51: {seen}'


# --- seeding -------------------------------------------------------------------------------------

def test_the_same_seed_deals_the_same_cards():
    """§6.7. The compiled generator is numba's own, which is why `seed` is compiled too."""
    def run():
        dealing.seed(17)
        deck = dealing.fresh(STANDARD)
        hands = np.zeros((2, 6), dtype=np.int64)
        return [(hands.copy(), int(dealing.deal(deck, 6, hands)))[1] for _ in range(50)]

    assert run() == run()


def test_a_different_seed_deals_different_cards():
    def run(value):
        dealing.seed(value)
        deck = dealing.fresh(STANDARD)
        hands = np.zeros((2, 6), dtype=np.int64)
        return [int(dealing.deal(deck, 6, hands)) for _ in range(50)]

    assert run(17) != run(18)


# --- draw, over a float distribution -------------------------------------------------------------

def test_draw_returns_an_index_in_range_and_follows_the_weights():
    weights = np.array([5, 1, 9, 3, 2, 8, 4, 6], dtype=np.int64)
    cdf = cumulative(weights, np.float64)
    seen = np.zeros(len(weights), dtype=np.int64)
    dealing.seed(5)
    _tally_draw(cdf, 200_000, seen)
    assert seen.sum() == 200_000
    assert chi_square(seen, weights) < 30.0, f'7 df, expected near 7: {seen}'


def test_draw_skips_a_zero_weight_class():
    weights = np.array([4, 0, 7, 0, 0, 5], dtype=np.int64)
    cdf = cumulative(weights, np.float64)
    seen = np.zeros(len(weights), dtype=np.int64)
    dealing.seed(6)
    _tally_draw(cdf, 100_000, seen)
    assert list(seen[[1, 3, 4]]) == [0, 0, 0], 'a zero-width class was drawn'
    assert all(seen[[0, 2, 5]] > 0)


# --- draw_counts, over integer counts ------------------------------------------------------------

def test_draw_counts_follows_the_weights():
    weights = np.array([5, 1, 9, 3, 2, 8, 4, 6], dtype=np.int64)
    cdf = cumulative(weights, np.int32)
    seen = np.zeros(len(weights), dtype=np.int64)
    dealing.seed(7)
    _tally_counts(cdf, 200_000, seen)
    assert chi_square(seen, weights) < 30.0, f'7 df, expected near 7: {seen}'


def test_draw_counts_never_draws_a_zero_width_class():
    """
    The invariant §6.6 is written around. It holds *exactly* here rather than with probability one:
    the sample is an integer in `[0, total)` and the search takes the first entry strictly greater
    than it, so an entry equal to its predecessor can never be selected.
    """
    weights = np.array([4, 0, 7, 0, 0, 5, 0], dtype=np.int64)
    cdf = cumulative(weights, np.int32)
    seen = np.zeros(len(weights), dtype=np.int64)
    dealing.seed(8)
    _tally_counts(cdf, 200_000, seen)
    assert list(seen[[1, 3, 4, 6]]) == [0, 0, 0, 0], 'a zero-width class was drawn'
    assert all(seen[[0, 2, 5]] > 0), 'a class with weight became unreachable'


def test_draw_counts_reaches_a_class_of_weight_one_among_large_ones():
    """A rare class must stay reachable: this is what a collided cumulative entry would destroy."""
    weights = np.array([10_000, 1, 10_000, 1, 10_000], dtype=np.int64)
    cdf = cumulative(weights, np.int32)
    seen = np.zeros(len(weights), dtype=np.int64)
    dealing.seed(9)
    _tally_counts(cdf, 2_000_000, seen)
    assert seen[1] > 0 and seen[3] > 0, f'a weight-one class was never drawn: {seen}'


def test_draw_counts_is_exact_where_float32_would_have_collided():
    """
    §6.6's case in miniature, at the scale that matters: totals past `2^24` with weight-one classes
    either side. `int32` resolves them; `float32` cannot represent the boundaries at all.

    **Asserted on the table, not on a sample, and that is the point.** A weight-one class inside a
    total of 25 million is drawn about once in 25 million, so no affordable number of draws
    distinguishes "lost to rounding" from "not drawn yet" -- which is precisely why storing these
    counts as `float32` fails quietly. The corruption is in the table; the sampler reading it stays
    correct, and every draw it returns is legal. So the table is what gets checked.
    """
    base = 2 ** 24
    weights = np.array([base, 1, 1, base // 2], dtype=np.int64)

    exact = cumulative(weights, np.int32)
    assert len(set(exact.tolist())) == len(weights), 'int32 kept every boundary distinct'
    assert np.all(np.diff(exact) > 0), 'every class has width, so every class can be drawn'

    lossy = cumulative(weights, np.float32)
    assert len(set(lossy.tolist())) < len(weights), \
        'float32 was expected to collide here -- if it did not, the premise has changed'
    widths = np.diff(lossy)
    assert widths[0] == 0.0, 'one weight-one class lost its width entirely and can never be drawn'
    assert widths[1] == 2.0, 'and its neighbour absorbed the mass, so it is drawn twice as often'


def test_float32_loses_half_the_cumulative_counts_above_two_to_the_24():
    """
    The measurement §6.6 quotes, kept as a test so the figure in the docstring cannot drift from the
    arithmetic. Above `2^24` the float32 spacing is exactly 2, so one count in two is lost.
    """
    last = np.arange(TOTAL - 2_000_000, TOTAL, dtype=np.int64)
    assert int((np.diff(last.astype(np.float32)) == 0).sum()) == 999_999
    assert len(np.unique(last.astype(np.float32))) == 1_000_001
    assert int((np.diff(last.astype(np.int32)) == 0).sum()) == 0, 'int32 holds C(52,6) exactly'


def test_draw_counts_handles_a_total_past_two_to_the_24():
    """`C(52, 6)` is the real total, and it is the reason the table is int32 rather than float32."""
    weights = np.array([TOTAL // 2, TOTAL - TOTAL // 2], dtype=np.int64)
    cdf = cumulative(weights, np.int32)
    assert int(cdf[-1]) == TOTAL
    seen = np.zeros(2, dtype=np.int64)
    dealing.seed(11)
    _tally_counts(cdf, 200_000, seen)
    assert chi_square(seen, weights) < 12.0, f'1 df, expected near 1: {seen}'


def test_a_single_class_is_always_drawn():
    cdf = cumulative([7], np.int32)
    seen = np.zeros(1, dtype=np.int64)
    dealing.seed(12)
    _tally_counts(cdf, 1_000, seen)
    assert seen[0] == 1_000


# --- the scaling contract, which is easy to read the wrong way ------------------------------------

@njit(cache=True)
def _tally_at(cdf, uniforms, out):
    for i in range(uniforms.shape[0]):
        out[dealing.draw_at(cdf, uniforms[i])] += 1


def test_draw_at_normalises_the_cumulative_weights_itself():
    """
    **`draw_at` does not require the weights to sum to one**, and the name does not say so.

    It scales the uniform by `cdf[-1]`, which is the same contract `draw` documents and the thing
    that lets `draw_counts` take raw integer counts and `draw_softmax` accumulate exponentials
    straight into cumulative form. Asserted as *identical* output rather than as a matching
    distribution: the same uniform must select the same index whatever the weights were scaled by,
    which is a stronger statement than two histograms agreeing and cannot pass by luck.
    """
    weights = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    uniforms = np.random.default_rng(0).random(4000)
    for scale in (1.0 / weights.sum(), 1.0, 7.0, 1e6):
        got = np.zeros(len(weights), dtype=np.int64)
        _tally_at(np.cumsum(weights * scale), uniforms, got)
        if scale == 1.0 / weights.sum():
            want = got
        assert np.array_equal(got, want), f'scaling the weights by {scale} changed the draw'

    share = want / want.sum()
    assert np.allclose(share, weights / weights.sum(), atol=0.02)


def test_draw_and_draw_at_are_one_implementation():
    """`draw` is `draw_at` with the global stream, so the same uniform must give the same index."""
    cdf = np.cumsum(np.array([2.0, 5.0, 1.0, 9.0]))
    for got in (0.0, 0.1, 0.49, 0.5, 0.9999):
        want = int(np.searchsorted(cdf, got * cdf[-1], side='left'))
        assert int(dealing.draw_at(cdf, got)) == want


def test_a_zero_weight_entry_is_not_drawn():
    """
    A plateau in the cumulative weights is an action the distribution excluded -- a card the solved
    strategy puts no mass on, or a class of zero width (§6.6). The search returns the *first* index
    reaching the uniform, so a plateau's upper entries are unreachable by construction.

    The single exception is an exactly-zero uniform against a leading zero, which is one draw in
    `2^53` and is documented here rather than branched on in the sampler.
    """
    weights = np.array([0.0, 4.0, 0.0, 0.0, 6.0, 0.0])
    uniforms = np.random.default_rng(1).random(20_000)
    got = np.zeros(len(weights), dtype=np.int64)
    _tally_at(np.cumsum(weights), uniforms, got)
    assert got[[0, 2, 3, 5]].tolist() == [0, 0, 0, 0]
    assert got[1] + got[4] == len(uniforms)
    assert int(dealing.draw_at(np.cumsum(weights), 0.0)) == 0, 'the documented exception'


def test_draw_softmax_at_takes_values_and_draw_at_takes_a_cumulative_distribution():
    """
    The two are not interchangeable and the failure would be silent: `draw_softmax_at` exponentiates
    what it is given, so handing it a cumulative distribution samples from `exp` of one.
    """
    values = np.array([0.0, 1.0, 2.0])
    scratch = np.zeros(3)
    hot = np.zeros(3, dtype=np.int64)
    for u in np.random.default_rng(2).random(6000):
        hot[dealing.draw_softmax_at(values, 3, 1.0, scratch, u)] += 1

    want = np.exp(values) / np.exp(values).sum()
    assert np.allclose(hot / hot.sum(), want, atol=0.02)
    # the same values read as a cumulative distribution are a different -- and wrong -- answer
    assert not np.allclose(want, np.diff(np.concatenate(([0.0], values))) / values[-1], atol=0.02)


def test_draw_softmax_at_spends_no_draw_when_it_is_greedy():
    """
    At or below zero temperature the uniform is unread, so a caller need not branch on temperature
    to decide whether to spend one from its own stream (§9.2).
    """
    values = np.array([1.0, 9.0, 3.0])
    scratch = np.zeros(3)
    assert {int(dealing.draw_softmax_at(values, 3, 0.0, scratch, u))
            for u in (0.0, 0.25, 0.5, 0.99)} == {1}

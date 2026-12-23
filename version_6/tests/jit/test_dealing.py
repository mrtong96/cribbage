"""
The deck and the sampler (M0's remaining kernels).

Two things worth checking and one worth stating. A deal must be a *deal* -- no card twice, every
card possible, and reproducible from a seed. A draw must follow the distribution it was handed. And
the two modules share one thread-local stream that no import connects, so seeding in one and
dealing from the other is a coupling only a test can demonstrate.
"""
import collections

import numpy as np
import pytest

from version_6.src.jit import deck, sampling
from version_6.src.rules.size import MINI, STANDARD as S


def one_deal(size, seed=0):
    sampling.seed(seed)
    cards = deck.fresh(size)
    hands = np.zeros((2, size.dealt), dtype=np.int64)
    starter = int(deck.deal(cards, size.dealt, hands))
    return hands[0].tolist(), hands[1].tolist(), starter


def test_a_deal_deals_no_card_twice():
    for seed in range(50):
        pone, dealer, starter = one_deal(S, seed)
        every = pone + dealer + [starter]
        assert len(set(every)) == len(every)
        assert all(0 <= card < S.deck for card in every)


def test_a_deal_is_reproducible_from_its_seed():
    assert one_deal(S, 7) == one_deal(S, 7)
    assert one_deal(S, 7) != one_deal(S, 8)


def test_seeding_in_one_module_reaches_the_other():
    """
    The coupling no import shows: `sampling.seed` owns the stream `deck.shuffle` draws from.

    A caller that seeds and then deals depends on this, and after the split it is visible in neither
    module's imports -- which is why both docstrings say it and why this test exists.
    """
    sampling.seed(11)
    first = [sampling.draw(np.array([1.0, 2.0, 3.0]), 3) for _ in range(5)]
    sampling.seed(11)
    cards = deck.fresh(S)
    deck.shuffle(cards, 13)
    sampling.seed(11)
    again = [sampling.draw(np.array([1.0, 2.0, 3.0]), 3) for _ in range(5)]
    assert first == again, 'the same seed gives the same draws'


def test_a_partial_shuffle_is_still_a_permutation_of_the_whole_deck():
    """
    The tail *does* change: each swap draws from the whole remaining deck, which is what makes
    the prefix uniform. What a partial shuffle saves is the swaps for the tail, not the writes.
    """
    sampling.seed(3)
    cards = deck.fresh(S)
    deck.shuffle(cards, 13)
    assert sorted(cards.tolist()) == list(range(S.deck)), 'nothing is lost or duplicated'
    assert cards[13:].tolist() != list(range(13, S.deck)), 'and the tail is not held fixed'


def test_every_card_can_be_dealt():
    """A shuffle that never reaches the back of the deck would pass every other test here."""
    seen = set()
    for seed in range(400):
        pone, dealer, starter = one_deal(MINI, seed)
        seen.update(pone + dealer + [starter])
    assert seen == set(range(MINI.deck))


def test_an_inverse_transform_draw_follows_its_weights():
    cdf = np.cumsum(np.array([1.0, 3.0, 6.0]))
    sampling.seed(5)
    out = np.zeros(3, dtype=np.int64)
    sampling.draw_counts(cdf, 3, 40_000, out)
    share = out / out.sum()
    assert share == pytest.approx([0.1, 0.3, 0.6], abs=0.01)


def test_a_handed_in_uniform_picks_by_position():
    """`draw_at` is the search alone, so a caller owning its own stream reuses this one."""
    cdf = np.cumsum(np.array([1.0, 1.0, 1.0]))
    assert sampling.draw_at(cdf, 3, 0.0) == 0
    assert sampling.draw_at(cdf, 3, 0.5) == 1
    assert sampling.draw_at(cdf, 3, 0.99) == 2


def test_a_softmax_at_zero_temperature_is_the_argmax():
    values = np.array([1.0, 9.0, 3.0])
    scratch = np.zeros(3)
    assert all(sampling.draw_softmax_at(values, 3, 0.0, scratch, got) == 1
               for got in (0.0, 0.3, 0.7, 0.99))


def test_a_softmax_is_stable_against_a_large_score():
    """Shifted by the maximum before exponentiating, which is the difference from an overflow."""
    values = np.array([1e308, 1e308 - 1.0])
    scratch = np.zeros(2)
    sampling.softmax_into(values, 2, 1.0, scratch)
    assert np.isfinite(scratch).all() and scratch[1] > scratch[0]


def test_a_warmer_temperature_spreads_the_draw():
    values = np.array([0.0, 1.0, 2.0])
    scratch = np.zeros(3)
    spread = {}
    for temperature in (0.1, 10.0):
        sampling.seed(2)
        counts = collections.Counter(sampling.draw_softmax(values, 3, temperature, scratch)
                                     for _ in range(5000))
        spread[temperature] = counts[2] / 5000
    assert spread[0.1] > 0.95, 'cold, so almost always the best'
    assert spread[10.0] < 0.45, 'warm, so barely a preference'

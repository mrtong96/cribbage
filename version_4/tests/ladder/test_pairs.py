"""
Paired games (DESIGN.md §11.2.1).

The pairing exists to difference away the two large noise sources — the cards, and who dealt
first — rather than average them down. So the tests worth writing are the ones that check the
pairing is *actually* held fixed: same deck both halves, seat swapped, and the bots' own randomness
independent. A pairing that quietly reshuffles between halves still runs, still produces plausible
numbers, and silently costs most of the variance reduction it was built for.
"""
import pytest

from version_4.src.ladder.bots import random_policy, simple_policy
from version_4.src.ladder.pairs import Outcome, Series, play_pair, play_series
from version_4.src.rules.seats import Player as Person

RANDOM = random_policy()
SIMPLE = simple_policy()


# --- what is held fixed -------------------------------------------------------------------------

def test_both_halves_are_dealt_the_same_cards():
    """
    The variance reduction rests entirely on this.

    Hand *k* must be the same thirteen cards in both games, so each bot plays both sides of every
    deal — otherwise the pair is just two unrelated games and the differencing buys nothing.
    """
    pair = play_pair(RANDOM, SIMPLE, seed=5)
    for first, second in zip(pair.dealt_first.hands, pair.dealt_second.hands):
        assert first.deal == second.deal


def test_the_first_deal_is_the_only_thing_that_swaps():
    pair = play_pair(RANDOM, SIMPLE, seed=5)
    assert pair.dealt_first.first_dealer is Person.FIRST
    assert pair.dealt_second.first_dealer is Person.SECOND


def test_a_pair_reproduces_from_its_seed():
    left, right = play_pair(RANDOM, SIMPLE, seed=9), play_pair(RANDOM, SIMPLE, seed=9)
    assert left.outcome is right.outcome
    assert left.hands == right.hands


def test_different_seeds_deal_differently():
    assert (play_pair(RANDOM, SIMPLE, seed=1).dealt_first.hands[0].deal
            != play_pair(RANDOM, SIMPLE, seed=2).dealt_first.hands[0].deal)


def test_the_two_bots_draw_independently():
    """
    A policy playing itself must not mirror.

    Sharing one stream across a pair is not even well defined — different play sequences consume
    different amounts of it — so both sides being identical would be a bug, not a symmetry.
    """
    outcomes = {play_pair(RANDOM, RANDOM, seed=seed).outcome for seed in range(12)}
    assert outcomes != {Outcome.SPLIT}


# --- outcomes -----------------------------------------------------------------------------------

def test_a_pair_resolves_to_one_of_three_outcomes():
    pair = play_pair(SIMPLE, RANDOM, seed=3)
    assert pair.outcome in set(Outcome)


def test_a_win_means_both_halves_were_taken():
    """A pair is scored on games taken, so the outcome must match the records."""
    for seed in range(15):
        pair = play_pair(SIMPLE, RANDOM, seed=seed)
        taken = sum(record.winner is Person.FIRST
                    for record in (pair.dealt_first, pair.dealt_second))
        assert pair.outcome is {2: Outcome.WIN, 1: Outcome.SPLIT, 0: Outcome.LOSS}[taken]


def test_the_outcome_scores_are_the_usual_convention():
    assert (Outcome.WIN.score, Outcome.SPLIT.score, Outcome.LOSS.score) == (1.0, 0.5, 0.0)


def test_every_game_has_a_winner():
    """A single game to 121 cannot be drawn — only a pair can (§11.2.2's draw parameter)."""
    pair = play_pair(SIMPLE, RANDOM, seed=4)
    assert pair.dealt_first.winner is not None and pair.dealt_second.winner is not None


# --- series -------------------------------------------------------------------------------------

def test_a_series_tallies_every_pair():
    series = play_series(SIMPLE, RANDOM, pairs=12, seed=1)
    assert series.pairs == 12
    assert series.wins + series.splits + series.losses == 12
    assert (series.first, series.second) == ('simple', 'random')


def test_a_series_reproduces_from_its_seed():
    assert (play_series(SIMPLE, RANDOM, pairs=8, seed=2)
            == play_series(SIMPLE, RANDOM, pairs=8, seed=2))


def test_the_better_policy_wins_the_series():
    """
    The instrument's sanity check: a one-ply bot must beat uniform play convincingly.

    If this fails, nothing downstream — ratings, LOS, calibration — means anything.
    """
    series = play_series(SIMPLE, RANDOM, pairs=40, seed=0)
    assert series.edge > 0.5


def test_the_derived_rates_agree_with_the_tally():
    series = Series('a', 'b', wins=30, splits=50, losses=20)
    assert series.pairs == 100
    assert series.decisive == 50
    assert series.split_rate == pytest.approx(0.5)
    assert series.edge == pytest.approx(0.1)


def test_an_empty_series_does_not_divide_by_zero():
    empty = Series('a', 'b')
    assert (empty.pairs, empty.edge, empty.split_rate) == (0, 0.0, 0.0)

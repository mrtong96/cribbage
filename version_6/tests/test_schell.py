"""
The crib term against a published table, which is outside this project (M14, §4.3f, §4.3p).

Every other strength or accuracy number version_6 has is taken against version_5 or against
itself, and none of those can see a bias the two share. This comparison can, which makes one
failure mode worse than the rest: **a transcription error in the reference would not look like a
failure.** It would shift the whole comparison quietly and in a direction nobody could check,
because the thing being checked against is the thing that was mistyped.

So the tables are pinned first -- symmetry, the landmarks any cribbage player knows, and the
property the whole comparison rests on -- and the sampling convention second.
"""
import numpy as np
import pytest

from version_6.src.rules.cards import deck_of
from version_6.src.rules.size import STANDARD as S
from version_6.tools import schell

RANKS = schell.RANKS


def test_both_tables_are_square_and_symmetric():
    """A crib does not care which of the two cards is named first."""
    for name, got in (('own', schell.OWN_CRIB), ('their', schell.THEIR_CRIB)):
        m = np.array(got)
        assert m.shape == (13, 13), name
        assert np.allclose(m, m.T), f'{name} is not symmetric'
        assert (m > 2.0).all() and (m < 11.0).all(), f'{name} has a value off the scale'


def test_the_landmarks_are_right():
    """
    **The transcription guard.** These are the cells a cribbage player would notice, so an error
    in them fails here rather than propagating into §4.3p as a quiet offset.
    """
    five = RANKS.index('5')
    jack = RANKS.index('J')
    assert schell.OWN_CRIB[five][five] == pytest.approx(8.79)
    assert schell.THEIR_CRIB[five][five] == pytest.approx(9.37)
    assert schell.OWN_CRIB[five][jack] == pytest.approx(7.00)
    #: 5-5 is the best throw to either crib, which is the one ordering everybody agrees on
    for got in (schell.OWN_CRIB, schell.THEIR_CRIB):
        flat = [got[i][j] for i in range(13) for j in range(i, 13)]
        assert max(flat) == got[five][five]


def test_the_two_tables_differ_everywhere_and_in_one_direction():
    """
    **The property the comparison exists to measure** (§4.3p). A crib is four cards and a starter
    whichever seat owns it, so under an opponent throwing at random these two tables would be
    identical. Every cell differs, and always the same way, because the opponent feeds their own
    crib and starves the hero's -- which is §4.3f's correction, measured by somebody else.
    """
    own, their = np.array(schell.OWN_CRIB), np.array(schell.THEIR_CRIB)
    gap = np.array([their[i][j] - own[i][j] for i in range(13) for j in range(i, 13)])
    assert (gap > 0).all(), 'a cell where the opponent does not help their own crib'
    assert gap.mean() == pytest.approx(0.987, abs=0.005)
    assert 0.2 < gap.min() and gap.max() < 1.6


def test_a_drawn_hand_holds_the_throw_and_is_otherwise_a_legal_six():
    """
    **The convention that makes the comparison comparable** (§4.3p). Schell's number is marginal
    over the hero's other four cards and over suits, so the hands here are drawn uniformly given
    the two ranks -- not filtered to hands a good player would throw them from, because the table
    says "if you discard these two" and not "if discarding these two is right".
    """
    deck = np.array(deck_of(S), dtype=np.int64)
    rng = np.random.default_rng(4)
    for first, second in ((4, 4), (0, 12), (9, 10)):
        for _ in range(40):
            throw, hero = schell._drawn(rng, first, second, deck)
            assert len(throw) == 2 and len(hero) == S.dealt
            assert len(set(hero)) == S.dealt, 'a card was dealt twice'
            assert set(throw) <= set(hero)
            assert sorted(c // S.suits for c in throw) == sorted((first, second))


def test_a_pair_of_one_rank_draws_two_suits():
    """`5-5` is two different fives, and drawing suits with replacement would deal one card twice."""
    deck = np.array(deck_of(S), dtype=np.int64)
    rng = np.random.default_rng(5)
    for _ in range(200):
        throw, _ = schell._drawn(rng, 4, 4, deck)
        assert throw[0] != throw[1]


def test_every_reported_arm_is_one_the_run_computes():
    """`ARMS` is read by both the printing and the saved artifact, so it cannot describe one."""
    assert 'uniform' in schell.ARMS and 'placeholder' in schell.ARMS
    for seat in ('dealer', 'pone'):
        assert seat in schell.ARMS and f'{seat}-pool-off' in schell.ARMS

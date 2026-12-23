"""
§9.2: the paired game, and the three things held fixed, swapped and let loose.

A single game is mostly a coin flip about who dealt first -- version_3 measured one matchup at 55.1%
with the first deal and 44.4% without. So the pair is the observation, and what makes it one is that
the deck is shared, the deal is swapped, and nothing else differs.
"""
import pytest

from version_5.src.ladder import pairs, rung
from version_5.src.model import shows
from version_5.src.rules.seats import Player
from version_5.src.rules.size import MINI as SMALL


@pytest.fixture(scope='module')
def rungs():
    return rung.Uniform(SMALL), rung.Heuristic(SMALL, shows.table_for(SMALL))


def seats(rungs, seed=(1, 2)):
    anchor, simple = rungs
    return (anchor.name, anchor.player(seed[0])), (simple.name, simple.player(seed[1]))


def test_the_deck_is_shared_and_only_the_deal_is_swapped(rungs):
    """
    The k-th hand of both games comes from identical cards, which is where the variance reduction
    lives. The games diverge in length once the scores do, and that is expected rather than a leak.
    """
    got = pairs.play_pair(*seats(rungs), seed=7, size=SMALL, keep=True)
    one, two = got.games
    assert one.first_dealer is Player.FIRST and two.first_dealer is Player.SECOND
    assert one.hands[0].deal == two.hands[0].deal
    assert one.seed == two.seed


def test_a_pair_scores_zero_a_half_or_one(rungs):
    """§9.3: a split is one game won each, so it is a number and not a third category."""
    for seed in range(12):
        got = pairs.play_pair(*seats(rungs), seed=seed, size=SMALL)
        assert got.score in (0.0, 0.5, 1.0)
        assert got.split == (got.score == 0.5)


def test_a_pair_is_reproducible_from_its_seed(rungs):
    """A stochastic bot that cannot replay a game is not debuggable (§9.1)."""
    first = pairs.play_pair(*seats(rungs), seed=19, size=SMALL, keep=True)
    again = pairs.play_pair(*seats(rungs), seed=19, size=SMALL, keep=True)
    assert first.score == again.score
    assert [one.laid for one in first.games[0].hands] == \
           [one.laid for one in again.games[0].hands]


def test_the_two_bots_do_not_share_a_stream(rungs):
    """
    §9.2: sharing a stream across a pair is not well defined, so the two sides get different ones.

    **The pair's own seed decides both**, which is what makes a pair replayable -- so a player's
    construction seed is deliberately overridden and cannot be what distinguishes the two sides.
    What distinguishes them is the offset `play_pair` applies, and the observable consequence is
    that a rung played against a copy of itself is a genuine contest: near a half, with decisive
    pairs in it. Two sides sharing one stream would not produce that.
    """
    anchor, _ = rungs
    got = pairs.play_series((anchor.name, anchor.player(1)), ('copy', anchor.player(1)),
                            200, seed=800, size=SMALL)
    assert got.decisive > 0, 'a shared stream would make every pair identical'
    assert got.score == pytest.approx(0.5, abs=0.12), f'self-play should be near even: {got!r}'

    left = pairs.play_pair(*seats(rungs), seed=5, size=SMALL, keep=True)
    right = pairs.play_pair(*seats(rungs), seed=6, size=SMALL, keep=True)
    assert left.games[0].hands[0].deal != right.games[0].hands[0].deal, 'a new seed, a new deck'


def test_a_series_carries_its_pairs_and_not_a_tally(rungs):
    """The rating fit needs this series' empirical variance, which a tally cannot supply (§9.3)."""
    got = pairs.play_series(*seats(rungs), 30, seed=200, size=SMALL)
    assert got.pairs == 30
    assert len(got.scores) == 30
    assert 0.0 <= got.score <= 1.0
    assert got.decisive + round(got.split_rate * 30) == 30


def test_the_better_rung_wins_the_series(rungs):
    """
    An informed discard beats uniform play, and a ladder that cannot see that is broken.

    §9.7's reason for having a heuristic rung at all: it catches a bot that is broken rather than
    merely weak, and it catches a *harness* that is.
    """
    got = pairs.play_series(*seats(rungs), 150, seed=400, size=SMALL)
    assert got.score < 0.25, f'uniform should lose heavily, got {got!r}'


def test_mirroring_pools_a_matchup_with_its_own_reverse(rungs):
    """
    §9.2 removes the first-deal advantage inside a pair and does not remove anything asymmetric
    about the two *names*, which at a board is a real difference between the seats.
    """
    got = pairs.swapped(*seats(rungs), 20, seed=600, size=SMALL)
    assert got.pairs == 40
    assert got.first == 'uniform' and got.second == 'heuristic'

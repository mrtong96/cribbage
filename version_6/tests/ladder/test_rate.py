"""
Bradley-Terry on the pair score, and what the fit can and cannot say (DESIGN.md §4.6, §9.3, §9.4).

**The model is plain because a split is one game won each.** That makes the expected score over
pairs identically the win rate over games, so a rating difference converts to a predicted score
with no third parameter in the way -- which is the half of §9.3 that is checked here by inverting
the conversion and getting the rating back.

**The weighting is the load-bearing part.** Two strong bots split most of what they play and a
split says nothing about which is better, so a fit that assumed binomial variance would read
thousands of splits as thousands of coin flips. Each observation therefore weighs in by its own
empirical spread, and the test for it is the one that matters in practice: a matchup that split
every pair must not dominate the field.

**The residual is the honest part.** A field is a one-dimensional summary of strength, and that is
an assumption rather than a fact -- so the fit reports how badly it had to stretch to fit what it
saw. The test for that is a field that genuinely is not one-dimensional, where the number has to
be large rather than merely non-zero.
"""
import math

import numpy as np
import pytest

from version_6.src.bot.simple import Greedy, Uniform
from version_6.src.ladder import rate
from version_6.src.ladder.pairs import Observation

ANCHOR = rate.ANCHOR


def seen(first: str, second: str, score: float, pairs: int = 400, splits: float = 0.0):
    """
    An observation with a chosen mean, built from pairs rather than asserted.

    `splits` is the share of pairs that said nothing, which is how a matchup's own spread -- and
    so its weight in the fit -- is set independently of its score.
    """
    split = round(pairs * splits)
    rest = pairs - split
    wins = round(rest * (score - 0.5 * splits) / (1.0 - splits)) if rest else 0
    scores = (1.0,) * wins + (0.0,) * (rest - wins) + (0.5,) * split
    return Observation(first, second, (0, 0), scores, 0)


def test_four_hundred_points_is_a_score_of_nine_tenths():
    """The convention the scale exists for, so a difference needs no table to be read."""
    assert rate._expected(400.0) == pytest.approx(10.0 / 11.0)
    assert rate._expected(0.0) == pytest.approx(0.5)
    assert rate._expected(-400.0) == pytest.approx(1.0 / 11.0)


def test_the_fit_recovers_the_rating_difference_a_score_implies():
    """
    One matchup, inverted. A score of `p` between two rungs is a rating gap of
    `SCALE * log10(p / (1 - p))`, and with only two rungs the fit has nothing else to balance,
    so it must land on exactly that.
    """
    got = rate.fit([seen('strong', ANCHOR, 0.75)])
    want = rate.SCALE * math.log10(0.75 / 0.25)
    assert got.rating(ANCHOR) == 0.0, 'the anchor does not move'
    assert got.rating('strong') == pytest.approx(want, rel=1e-6)
    assert got.expected('strong', ANCHOR) == pytest.approx(0.75, abs=1e-6)


def test_the_anchor_stays_where_it_is_put_and_must_be_in_the_field():
    """
    §9.4's complaint is about the zero *moving*. A field fitted without its anchor would get one
    somewhere else and read plausibly, so this refuses rather than choosing.
    """
    got = rate.fit([seen('a', ANCHOR, 0.7), seen('b', ANCHOR, 0.6), seen('a', 'b', 0.55)])
    assert got.rating(ANCHOR) == 0.0 and got.anchor == ANCHOR
    assert got.rating('a') > got.rating('b') > 0.0
    with pytest.raises(ValueError, match='nothing to anchor'):
        rate.fit([seen('a', 'b', 0.7)])
    with pytest.raises(ValueError, match='at least one observation'):
        rate.fit([])


def test_a_rung_observed_against_itself_contributes_nothing():
    """
    **What a symmetry control looks like to the fit: a zero row.**

    `observe(rung, rung)` names one rung twice, and that observation carries no information about
    an ordering -- it is the harness checking itself. The two terms of its derivative are equal
    and opposite, so they have to cancel; a fit that wrote the second over the first instead reads
    the control as that rung losing to nobody and drags its rating down. Tested by insisting the
    field is unmoved, which is stronger than insisting it is finite.
    """
    real = [seen('strong', ANCHOR, 0.9), seen('weak', ANCHOR, 0.55)]
    alone = rate.fit(real)
    control = Observation('strong', 'strong', (0, 0), (0.5,) * 400, 0)
    with_it = rate.fit(real + [control])
    assert np.allclose(alone.ratings, with_it.ratings)
    assert with_it.residual == pytest.approx(alone.residual)


def test_an_observation_with_no_spread_cannot_divide_by_zero():
    """
    The floor on `error`, from the fit's side: a weight of `1 / 0` would be the whole field.

    What the floor does **not** do is referee a disagreement. Two rungs that split every pair
    against each other, while the rest of the field says one is far ahead, are contradictory
    evidence -- the fit sides with the most precise observation, which is the correct behaviour of
    a weighted fit, and the residual is what says the field is no longer one-dimensional. That
    alarm is the deliverable here, not a rating that quietly looks reasonable.
    """
    conflict = rate.fit([seen('strong', ANCHOR, 0.9), seen('weak', ANCHOR, 0.55),
                         Observation('strong', 'weak', (0, 0), (0.5,) * 400, 0)])
    assert np.isfinite(conflict.ratings).all() and np.isfinite(conflict.covariance).all()
    agreed = rate.fit([seen('strong', ANCHOR, 0.9), seen('weak', ANCHOR, 0.55)])
    assert conflict.residual > 5.0 * max(agreed.residual, 1e-6), conflict.table()


def test_a_matchup_with_fewer_pairs_moves_the_field_less():
    """
    The weighting read the other way round: evidence is weighed, not counted.

    Two observations of one matchup that disagree, one of them twenty times the size. The fit has
    to land nearer the larger, and a fit that averaged them would sit halfway.
    """
    big, small = seen('a', ANCHOR, 0.8, pairs=2000), seen('a', ANCHOR, 0.55, pairs=100)
    got = rate.fit([big, small])
    assert got.expected('a', ANCHOR) > 0.75
    assert got.expected('a', ANCHOR) < 0.8


def test_the_likelihood_of_superiority_is_a_probability_about_the_difference():
    """
    §9.4's question, stated once in this module and nowhere else.

    Three properties define it: a rung is not better than itself, the two directions are
    complementary, and a wide gap measured over many pairs is near certainty.
    """
    got = rate.fit([seen('strong', ANCHOR, 0.9), seen('weak', ANCHOR, 0.52),
                    seen('strong', 'weak', 0.85)])
    assert got.los('strong', 'strong') == 0.5
    assert got.los('strong', 'weak') + got.los('weak', 'strong') == pytest.approx(1.0)
    assert got.los('strong', 'weak') > 0.99
    assert got.los('weak', ANCHOR) < got.los('strong', ANCHOR)

    board = got.matrix()
    assert board.shape == (3, 3)
    assert np.allclose(np.diag(board), 0.5)
    assert np.allclose(board + board.T, 1.0)


def test_a_field_that_fits_reports_a_small_residual_and_one_that_cannot_does_not():
    """
    **The number that says whether a rating table means anything.**

    A field of ratings asserts that strength is one-dimensional. Three rungs in a cycle, each
    beating the next, is the clearest case where it is not: no assignment of numbers reproduces
    it, so the fit has to stretch and the residual is what says so. A ladder reporting ratings for
    such a field is summarising something that is not there.
    """
    transitive = rate.fit([seen('a', ANCHOR, 0.8), seen('b', ANCHOR, 0.65),
                           seen('a', 'b', rate._expected(
                               rate.SCALE * (math.log10(0.8 / 0.2) - math.log10(0.65 / 0.35))))])
    cycle = rate.fit([seen('a', 'b', 0.8), seen('b', 'c', 0.8), seen('c', 'a', 0.8),
                      seen('a', ANCHOR, 0.6), seen('b', ANCHOR, 0.6), seen('c', ANCHOR, 0.6)])
    assert transitive.residual < 1.0, transitive.table()
    assert cycle.residual > 5.0 * transitive.residual, cycle.table()


def test_the_table_orders_the_field_and_prices_it_against_the_anchor():
    """What a reader is handed: strongest first, and each rung's score against zero."""
    got = rate.fit([seen('strong', ANCHOR, 0.9), seen('weak', ANCHOR, 0.6)])
    lines = got.table().splitlines()
    assert [one.split()[0] for one in lines[1:]] == ['strong', 'weak', ANCHOR]
    assert lines[-1].endswith('0.5000'), 'the anchor scores a half against itself'
    assert f'{0.9:.4f}' in lines[1]


def test_the_anchor_is_the_name_the_uniform_rung_answers_to():
    """
    The one thing that keeps zero meaning "plays at random" rather than "whoever was weakest".

    The string lives in two packages -- what a bot is called, and what the ladder measures from --
    and this is the pin that keeps them the same. `Greedy` is checked beside it because a default
    name that collided would merge two rungs into one row without any error.
    """
    assert Uniform().name == rate.ANCHOR
    assert Greedy().name != Uniform().name


def test_the_table_prices_each_rung_against_the_rungs_either_side_of_it():
    """
    **What a reader is handed, and the one thing it must not be.**

    A rating is only ever read against another rating, so the uncertainty beside it has to be the
    uncertainty in a difference. The marginal one is mostly how far the field sits above the
    anchor, which every rung inherits alike -- quoting it row by row invites the comparison it
    cannot support, and a reader making that comparison gets the answer backwards.

    Both neighbours, so a row reads on its own: the top rung has nothing above it and the bottom
    nothing below, and every other step appears from both ends.
    """
    got = rate.fit([seen('top', 'middle', 0.56, pairs=2000, splits=0.7),
                    seen('middle', ANCHOR, 0.99, pairs=2000),
                    seen('top', ANCHOR, 0.99, pairs=2000)])
    lines = got.table().splitlines()
    assert [one.split()[0] for one in lines[1:]] == ['top', 'middle', ANCHOR]
    assert 'above' in lines[0] and 'below' in lines[0] and '+/-' not in lines[0]
    assert lines[1].count('--') == 1 and lines[3].count('--') == 1

    step, sigma = got.gap('top', 'middle')
    assert f'{step:+.1f} +/- {sigma:.1f}' in lines[1]
    #: and the same step read from the other end, with the sign the other way
    assert f'{-step:+.1f} +/- {sigma:.1f}' in lines[2]


def test_a_step_is_known_better_than_either_rating_it_is_between():
    """
    **Why the marginal error is the wrong number** (§4.6).

    Against the anchor a strong rung wins essentially every pair, so those pairs say "much
    better" and almost nothing about how much. That looseness is one quantity, inherited by every
    rung above the anchor, and it cancels in a difference between two of them -- so two rungs can
    each carry a wide error bar and still be separated far more finely than either is placed.
    """
    got = rate.fit([seen('top', 'middle', 0.56, pairs=2000, splits=0.7),
                    seen('middle', ANCHOR, 0.99, pairs=2000),
                    seen('top', ANCHOR, 0.99, pairs=2000)])
    marginal = [math.sqrt(got.covariance[got.names.index(one), got.names.index(one)])
                for one in ('top', 'middle')]
    _, sigma = got.gap('top', 'middle')

    assert sigma < min(marginal) / 2.0, f'step {sigma:.2f} against marginals {marginal}'
    #: against the pinned anchor the two coincide, because there is nothing shared left to cancel
    assert got.gap('middle', ANCHOR)[1] == pytest.approx(marginal[1])


def test_a_rung_against_itself_has_no_gap_and_no_preference():
    """The degenerate case, which `table` reaches for a field of one and `los` for the diagonal."""
    got = rate.fit([seen('top', ANCHOR, 0.8)])
    assert got.gap('top', 'top') == (0.0, 0.0)
    assert got.los('top', 'top') == 0.5

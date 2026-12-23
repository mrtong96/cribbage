"""
§9.3 and §9.4: the rating model, and the two things that make it mean something.

**A split is not a draw**, so the model is plain Bradley-Terry on the score. **A series is one
observation weighted by its own empirical variance**, which is what stops 16,000 pairs that mostly
split reading as 16,000 coin flips. And zero stays uniform play, because an anchor that moves makes
each run's numbers incomparable with the last.
"""
import numpy as np
import pytest

from version_5.src.ladder import rate


def drawn(a, b, truth, pairs, agree, rng):
    """
    Pairs sampled through the model they will be fitted with.

    **A pair is two games**, so `agree` -- how often the shared deck sends both the same way -- is
    what produces splits. Drawing splits from a separate coin instead would pull every observed
    score toward one half and the fit would faithfully recover the compressed number, which is a
    way to make a working fitter look broken.
    """
    p = rate._expected(truth[a] - truth[b])
    out = []
    for _ in range(pairs):
        if rng.random() < agree:
            out.append(float(rng.random() < p))
        else:
            out.append((float(rng.random() < p) + float(rng.random() < p)) / 2.0)
    return rate.Series(a, b, tuple(out))


@pytest.fixture(scope='module')
def field():
    truth = {'uniform': 0.0, 'heuristic': 250.0, 'ev': 520.0, 'band-239': 560.0}
    rng = np.random.default_rng(3)
    names = list(truth)
    series = [drawn(a, b, truth, 3000, 0.35, rng)
              for i, a in enumerate(names) for b in names[i + 1:]]
    return truth, rate.fit(series)


def test_it_recovers_ratings_it_was_given(field):
    """The fit is only worth reading if it inverts its own generator."""
    truth, got = field
    for name, want in truth.items():
        assert got.rating(name) == pytest.approx(want, abs=25.0)
    assert got.residual < 1.5, 'a field that does not fit is one where strength is not a scalar'


def test_four_hundred_points_is_a_ninety_percent_score(field):
    """§9.3: a rating difference means exactly one thing, read directly and without converting."""
    _, got = field
    assert rate._expected(400.0) == pytest.approx(0.909, abs=0.001)
    assert rate._expected(0.0) == 0.5


def test_the_anchor_stays_at_zero_and_must_be_present(field):
    """
    §9.4: re-pinning zero to whatever is strongest makes runs incomparable.

    Refused rather than defaulted, because silently anchoring elsewhere is exactly how a table's
    zero moves without anyone deciding that it should.
    """
    _, got = field
    assert got.rating('uniform') == 0.0
    assert got.covariance[got.names.index('uniform')].tolist() == [0.0] * len(got.names)

    with pytest.raises(ValueError, match='anchor'):
        rate.fit(got.series, anchor='nobody')


def test_a_series_is_weighted_by_its_own_spread_and_not_by_a_binomial_assumption():
    """
    §9.3, on version_4's own numbers: 13,498 of 16,000 pairs scored exactly 0.5.

    Assuming binomial variance reads that as 16,000 coin flips of variance 0.25. The empirical
    spread is far tighter, and on a real series the difference was LOS 0.97 against LOS 1.000.
    """
    got = rate.Series('a', 'b', tuple([0.5] * 13498 + [1.0] * 1400 + [0.0] * 1102))
    binomial = (0.25 / got.pairs) ** 0.5
    assert got.error < binomial / 2.0
    assert got.split_rate == pytest.approx(13498 / 16000, abs=1e-6)


def test_a_series_that_never_varied_does_not_claim_infinite_precision():
    """
    All-split is the case §9.3 is about, and it is where a confident answer is least warranted.

    The empirical variance is exactly zero there, so the weighting has to be floored or one such
    series would dominate the whole fit.
    """
    got = rate.Series('a', 'b', (0.5,) * 500)
    assert got.error == pytest.approx(0.5 / 500)
    assert got.decisive == 0

    fitted = rate.fit([got, rate.Series('uniform', 'a', (1.0,) * 40)], anchor='uniform')
    assert np.all(np.isfinite(fitted.ratings))


def test_los_is_a_probability_over_the_whole_field(field):
    """
    §9.4: LOS answers the question actually being asked, and pools evidence across the field.

    Checked for the properties a probability must have rather than against a number: a rung is
    never more than even against itself, and the matrix is antisymmetric about a half.
    """
    _, got = field
    matrix = got.matrix()
    for i, name in enumerate(got.names):
        assert got.los(name, name) == 0.5
        for j, other in enumerate(got.names):
            assert 0.0 <= matrix[i, j] <= 1.0
            assert matrix[i, j] + matrix[j, i] == pytest.approx(1.0, abs=1e-9)
    assert got.los('ev', 'uniform') > got.los('ev', 'band-239')


def test_pairs_are_never_fed_as_two_independent_games():
    """
    §9.3: the two games of a pair are negatively correlated by construction.

    Enforced by the type -- a `Series` holds pair scores in `{0, 0.5, 1}`, and there is no route
    into the fit that takes games. This asserts the shape rather than the arithmetic, because the
    failure it prevents is someone adding that route later.
    """
    got = rate.Series('a', 'b', (0.0, 0.5, 1.0))
    assert got.pairs == 3 and got.decisive == 2
    assert got.score == pytest.approx(0.5)

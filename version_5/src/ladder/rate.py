"""
Ratings and a likelihood-of-superiority matrix (DESIGN.md §9.3, §9.4).

**A split is one game won each, not a third kind of result.** It scores half, so the expected score
over pairs is identically the win rate over games and the model is plain Bradley-Terry on the score.
A rating difference then means exactly one thing: 400 points is a 0.90 expected score, read off
without converting anything. version_4 first modelled a split as a draw and fitted a Rao-Kupper
parameter for it; the error was upstream of the statistics, because a split was never a draw.

**A series is one observation, weighted by the empirical variance of its own pair scores**, and that
weighting is the load-bearing part rather than a refinement. Two strong bots split most of their
pairs, and a split carries no information about which is better. Assuming binomial variance would
read 16,000 pairs as 16,000 coin flips of variance 0.25 when 13,498 of them scored exactly 0.5 --
on a real version_4 series that was the difference between LOS 0.97 and LOS 1.000.

**The two games of a pair are never fed as separate observations.** They are negatively correlated
by construction (§9.2 swaps the deal and holds the deck), so treating them as independent throws
away the pairing that the design went to trouble to create.

**Zero is uniform play and stays there.** Re-pinning the anchor to whichever rung is currently
strongest makes each iteration's numbers incomparable with the last, which is the one thing an
anchor exists to prevent (§9.4).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: The Elo convention, so that 400 points is a 0.90 expected score (§9.3).
SCALE = 400.0
GROWTH = math.log(10.0) / SCALE

#: What every rating is measured from. A name rather than an index, because §9.4's complaint is
#: about the anchor *moving*, and an anchor identified positionally moves when the field does.
ANCHOR = 'uniform'


@dataclass(frozen=True, slots=True)
class Series:
    """
    One matchup's pairs. `scores` are per pair in `{0.0, 0.5, 1.0}` -- `first`'s share.

    Stored as the pair scores rather than as a win/loss/split tally because §9.3's weighting needs
    the empirical variance, and a tally that has already been summed cannot supply it.
    """

    first: str
    second: str
    scores: tuple[float, ...]

    @property
    def pairs(self) -> int:
        return len(self.scores)

    @property
    def decisive(self) -> int:
        """Pairs that were not split. The only ones carrying information about the ordering."""
        return int(sum(1 for one in self.scores if one != 0.5))

    @property
    def split_rate(self) -> float:
        return 1.0 - self.decisive / self.pairs if self.pairs else 0.0

    @property
    def score(self) -> float:
        return float(np.mean(self.scores)) if self.pairs else 0.5

    @property
    def error(self) -> float:
        """
        The standard error of `score`, from the **empirical** spread of this series' own pairs.

        Floored at `0.5 / pairs`, which is what one more decisive pair would move the mean by. A
        series whose pairs all scored the same has an empirical variance of exactly zero and would
        otherwise claim infinite precision -- most easily by splitting every pair, which is the
        case §9.3 is about and the one where a confident answer is least warranted.
        """
        if self.pairs < 2:
            return 0.5
        got = float(np.var(self.scores, ddof=1) / self.pairs) ** 0.5
        return max(got, 0.5 / self.pairs)

    def __repr__(self) -> str:
        return (f'<{self.first} vs {self.second}: {self.score:.4f} over {self.pairs:,} pairs, '
                f'{self.split_rate:.0%} split>')


@dataclass(frozen=True, slots=True)
class Field:
    """A fitted ladder: a rating per bot, and the uncertainty that makes LOS meaningful."""

    names: tuple[str, ...]
    ratings: np.ndarray
    covariance: np.ndarray
    series: tuple[Series, ...] = field(default_factory=tuple)
    anchor: str = ANCHOR
    #: how well the fitted ratings reproduce the observed series scores, in standard errors. A
    #: field that does not fit is one where strength is not one-dimensional, and the ratings are
    #: then a summary of something that is not there
    residual: float = 0.0

    def rating(self, name: str) -> float:
        return float(self.ratings[self.names.index(name)])

    def expected(self, first: str, second: str) -> float:
        """The score `first` is predicted to take against `second`, in `[0, 1]`."""
        return _expected(self.rating(first) - self.rating(second))

    def los(self, first: str, second: str) -> float:
        """
        The probability that `first` is genuinely stronger than `second`.

        The question a reader is actually asking -- "is this an improvement" is a probability, not a
        point estimate they have to convert -- and it pools evidence across the field, so a new bot
        inherits information from every game its opponents have already played (§9.4).
        """
        i, j = self.names.index(first), self.names.index(second)
        if i == j:
            return 0.5
        spread = (self.covariance[i, i] + self.covariance[j, j]
                  - 2.0 * self.covariance[i, j])
        if spread <= 0.0:
            return 1.0 if self.ratings[i] > self.ratings[j] else 0.0
        return _normal((self.ratings[i] - self.ratings[j]) / math.sqrt(spread))

    def matrix(self) -> np.ndarray:
        """`[i, j]` -- the probability that `i` is stronger than `j`, over the whole field."""
        n = len(self.names)
        return np.array([[self.los(self.names[i], self.names[j]) for j in range(n)]
                         for i in range(n)])

    def table(self) -> str:
        order = np.argsort(-self.ratings)
        rows = [f'{"rung":<16}{"rating":>9}{"+/-":>8}{"vs anchor":>11}']
        for at in order:
            sigma = math.sqrt(max(self.covariance[at, at], 0.0))
            rows.append(f'{self.names[at]:<16}{self.ratings[at]:>9.1f}{sigma:>8.1f}'
                        f'{_expected(self.ratings[at] - self.rating(self.anchor)):>11.4f}')
        return '\n'.join(rows)

    def __repr__(self) -> str:
        return (f'<field of {len(self.names)}, anchored at {self.anchor!r}, '
                f'{len(self.series)} series, residual {self.residual:.2f} sigma>')


def _expected(difference: float) -> float:
    return 1.0 / (1.0 + math.exp(-GROWTH * difference))


def _normal(z: float) -> float:
    """The standard normal CDF, through `erf` so this needs no scipy."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def fit(series, anchor: str = ANCHOR, rounds: int = 100, tolerance: float = 1e-9) -> Field:
    """
    Bradley-Terry ratings from a list of `Series`, with `anchor` pinned at zero.

    Gauss-Newton on the series scores, each weighted by `1 / error ** 2` -- §9.3's empirical
    weighting, applied where it belongs. The Jacobian is analytic (`d p / d r` is
    `GROWTH * p * (1 - p)`), so this needs no optimiser and no scipy, and the normal matrix it
    forms is also the covariance the LOS matrix reads.

    Raises if the anchor is not in the field: a ladder with a floating zero is one whose numbers
    cannot be compared with last week's, and silently anchoring elsewhere is how that happens.
    """
    series = tuple(series)
    if not series:
        raise ValueError('a field needs at least one series to fit')
    names = sorted({one.first for one in series} | {one.second for one in series})
    if anchor not in names:
        raise ValueError(
            f'{anchor!r} is not in this field ({names}), so there is nothing to anchor zero to. '
            f'§9.4: a rating table whose zero moves cannot be compared across runs.')
    at = {name: i for i, name in enumerate(names)}
    free = [i for i, name in enumerate(names) if name != anchor]
    spot = {i: k for k, i in enumerate(free)}

    ratings = np.zeros(len(names))
    observed = np.array([one.score for one in series])
    weight = np.array([1.0 / one.error ** 2 for one in series])
    pairs = [(at[one.first], at[one.second]) for one in series]

    normal = np.zeros((len(free), len(free)))
    for _ in range(rounds):
        predicted = np.array([_expected(ratings[i] - ratings[j]) for i, j in pairs])
        slope = GROWTH * predicted * (1.0 - predicted)
        normal = np.zeros((len(free), len(free)))
        gradient = np.zeros(len(free))
        for row, ((i, j), w, s) in enumerate(zip(pairs, weight, slope)):
            residual = observed[row] - predicted[row]
            terms = []
            if i in spot:
                terms.append((spot[i], s))
            if j in spot:
                terms.append((spot[j], -s))
            for k, dk in terms:
                gradient[k] += w * dk * residual
                for m, dm in terms:
                    normal[k, m] += w * dk * dm
        # a rung that played nobody, or only the anchor at a perfect score, leaves a singular row
        step = np.linalg.solve(normal + 1e-12 * np.eye(len(free)), gradient)
        ratings[free] += step
        if np.max(np.abs(step)) < tolerance:
            break

    covariance = np.zeros((len(names), len(names)))
    inverse = np.linalg.pinv(normal + 1e-12 * np.eye(len(free)))
    for a, i in enumerate(free):
        for b, j in enumerate(free):
            covariance[i, j] = inverse[a, b]

    predicted = np.array([_expected(ratings[i] - ratings[j]) for i, j in pairs])
    residual = float(np.sqrt(np.mean(((observed - predicted) ** 2) * weight)))
    return Field(tuple(names), ratings, covariance, series, anchor, residual)

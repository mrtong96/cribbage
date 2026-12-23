"""
Ratings, and the likelihood that one rung is better than another (DESIGN.md §4.6, §9.3, §9.4).

**A split is one game won each, not a third kind of result.** It scores half, so the expected score
over pairs is identically the win rate over games and the model is plain Bradley-Terry on the
score. A rating difference then means exactly one thing: 400 points is a 0.909 expected score, read
off without converting anything. version_4 first modelled a split as a draw and fitted a Rao-Kupper
parameter for it, and the error was upstream of the statistics, because a split was never a draw.

**An observation is one row, weighted by its own empirical variance.** `pairs.Observation.error` is
where that weighting is computed and why it matters; this is where it is applied. The two games of
a pair are never fed as separate rows -- they are negatively correlated by construction, since the
pairing holds the deck and swaps the deal, so splitting them discards the thing the design went to
trouble to create.

**Zero is uniform play and stays there.** Re-pinning the anchor to whichever rung is currently
strongest makes each run's numbers incomparable with the last, which is the one thing an anchor
exists to prevent. The anchor is named rather than indexed, because an anchor identified by
position moves when the field does.

**The likelihood of superiority is stated here and nowhere else** (§4.6). version_5 had it twice --
once on a comparison type and once on the field -- which is two chances to disagree about what
"better" means. There is one `Field.los`, and it is the question a reader is actually asking: "is
this an improvement" is a probability rather than a point estimate they have to convert. It also
pools evidence across the field, so a new rung inherits information from every game its opponents
have already played.

**A board does not enter the fit.** A rung is named by the region it solves, so a bot measured at
two boards is either one rung with two observations -- which pool, as two rows of the same pair of
names -- or two rungs with two names. What is not possible is one name meaning different things at
different boards, and that is a naming rule rather than something the arithmetic can enforce.
"""
import math
from dataclasses import dataclass, field

import numpy as np

#: the Elo convention, so that 400 points is a 0.909 expected score
SCALE = 400.0
GROWTH = math.log(10.0) / SCALE

#: what every rating is measured from, by name. `bot.simple.Uniform` answers to it
ANCHOR = 'uniform'


def _expected(difference: float) -> float:
    """The score a rating lead of `difference` predicts, in `[0, 1]`."""
    return 1.0 / (1.0 + math.exp(-GROWTH * difference))


def _normal(z: float) -> float:
    """The standard normal CDF, through `erf` so this needs no scipy."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass(frozen=True, slots=True)
class Field:
    """A fitted ladder: a rating per rung, and the uncertainty that makes a comparison mean one."""

    names: tuple
    ratings: np.ndarray
    covariance: np.ndarray
    observations: tuple = field(default_factory=tuple)
    anchor: str = ANCHOR
    #: how well the fitted ratings reproduce what was observed, in standard errors. A field that
    #: does not fit is one where strength is not one-dimensional, and the ratings are then a
    #: summary of something that is not there
    residual: float = 0.0

    def rating(self, name: str) -> float:
        return float(self.ratings[self.names.index(name)])

    def expected(self, first: str, second: str) -> float:
        """The score `first` is predicted to take against `second`, in `[0, 1]`."""
        return _expected(self.rating(first) - self.rating(second))

    def gap(self, first: str, second: str) -> tuple:
        """
        How far `first` is above `second`, and the uncertainty **in that difference**.

        **The quantity a ladder is read for**, and the reason a rating's own error bar is not it.
        A marginal error is mostly the uncertainty in where the whole field sits above the anchor,
        which every rung above it inherits alike: against `uniform` a strong rung wins essentially
        every pair, so those pairs say "much better" and almost nothing about how much. That one
        loose quantity is counted once per rung and cancels in a difference -- measured at a
        correlation of 0.978 between two rungs that had played each other, which is a difference
        known about twenty times better than either rating.

        So two rungs can each carry `+/- 16` and be separated at `+/- 3.5`, and a reader comparing
        their error bars would conclude the opposite of what the fit says.
        """
        i, j = self.names.index(first), self.names.index(second)
        spread = self.covariance[i, i] + self.covariance[j, j] - 2.0 * self.covariance[i, j]
        return float(self.ratings[i] - self.ratings[j]), math.sqrt(max(spread, 0.0))

    def los(self, first: str, second: str) -> float:
        """
        The probability that `first` is genuinely stronger than `second`.

        Read off the covariance the fit already formed, so the uncertainty in a comparison is the
        uncertainty in the *difference* -- two rungs that played each other a great deal can be
        separated confidently even where both are loosely placed against the field.
        """
        if first == second:
            return 0.5
        difference, sigma = self.gap(first, second)
        if sigma <= 0.0:
            return 1.0 if difference > 0 else 0.0
        return _normal(difference / sigma)

    def matrix(self) -> np.ndarray:
        """`[i, j]` is the probability that `i` is stronger than `j`, over the whole field."""
        return np.array([[self.los(one, other) for other in self.names] for one in self.names])

    def table(self) -> str:
        """
        The field strongest first, each rung against the rungs either side of it.

        **The uncertainty printed is on a step and never on a rating**, which is `gap`'s argument
        made in the one place most readers meet it. A table quoting a marginal error beside a
        rating invites exactly the comparison that error cannot support, and a reader who makes it
        gets the answer backwards -- so the column is not offered.

        Both neighbours rather than one, so a row can be read on its own: a rung is placed by what
        it beat and by what beat it, and a reader looking up the third rung should not have to
        find the second's row to learn the step between them.
        """
        order = list(np.argsort(-self.ratings))
        rows = [f'{"rung":<16}{"rating":>9}{"above":>20}{"below":>20}{"vs anchor":>11}']
        for place, at in enumerate(order):
            steps = []
            for other in (order[place - 1] if place else None,
                          order[place + 1] if place + 1 < len(order) else None):
                if other is None:
                    steps.append(f'{"--":>20}')
                    continue
                difference, sigma = self.gap(self.names[at], self.names[other])
                #: an edge nobody wins outright leaves the difference unbounded, which is a fact
                #: about the field and not a number -- printed as one it would wreck the column
                #: and read as a measurement
                spread = f'{sigma:.1f}' if sigma < 1e4 else 'unbounded'
                steps.append(f'{f"{difference:+.1f} +/- {spread}":>20}')
            rows.append(f'{self.names[at]:<16}{self.ratings[at]:>9.1f}{"".join(steps)}'
                        f'{_expected(self.ratings[at] - self.rating(self.anchor)):>11.4f}')
        return '\n'.join(rows)

    def __repr__(self) -> str:
        return (f'<field of {len(self.names)}, anchored at {self.anchor!r}, '
                f'{len(self.observations)} observation(s), residual {self.residual:.2f} sigma>')


def fit(observations, anchor: str = ANCHOR, rounds: int = 100, tolerance: float = 1e-9) -> Field:
    """
    Bradley-Terry ratings from `pairs.Observation`s, with `anchor` pinned at zero.

    Gauss-Newton on the observed scores, each weighted by `1 / error ** 2`. The Jacobian is
    analytic -- `d p / d r` is `GROWTH * p * (1 - p)` -- so this needs no optimiser and no scipy,
    and the normal matrix it forms is also the covariance `los` reads. One matrix per round rather
    than an accumulation per row, which is the same arithmetic written as the linear algebra it is.

    **Raises if the anchor is not in the field.** A ladder with a floating zero is one whose
    numbers cannot be compared with last week's, and quietly anchoring somewhere else is how that
    happens without anybody choosing it.
    """
    observations = tuple(observations)
    if not observations:
        raise ValueError('a field needs at least one observation to fit')
    names = sorted({one.first for one in observations} | {one.second for one in observations})
    if anchor not in names:
        raise ValueError(f'{anchor!r} is not in this field ({names}), so there is nothing to '
                         f'anchor zero to: a rating table whose zero moves cannot be compared '
                         f'across runs')

    at = {name: i for i, name in enumerate(names)}
    free = [i for i, name in enumerate(names) if name != anchor]
    spot = {i: k for k, i in enumerate(free)}
    played = [(at[one.first], at[one.second]) for one in observations]
    observed = np.array([one.score for one in observations])
    weight = np.array([1.0 / one.error ** 2 for one in observations])

    ratings = np.zeros(len(names))
    normal = np.zeros((len(free), len(free)))
    for _ in range(rounds):
        predicted = np.array([_expected(ratings[i] - ratings[j]) for i, j in played])
        slope = GROWTH * predicted * (1.0 - predicted)
        rows = np.zeros((len(observations), len(free)))
        for row, (i, j) in enumerate(played):
            #: accumulated rather than assigned, so a rung observed against **itself** cancels to
            #: a zero row. That is what a symmetry control is, and assigning would leave it
            #: reading as a loss by the rung to nobody
            if i in spot:
                rows[row, spot[i]] += slope[row]
            if j in spot:
                rows[row, spot[j]] -= slope[row]
        #: a rung that played nobody, or only the anchor at a perfect score, leaves a singular row
        normal = rows.T @ (weight[:, None] * rows) + 1e-12 * np.eye(len(free))
        step = np.linalg.solve(normal, rows.T @ (weight * (observed - predicted)))
        ratings[free] += step
        if np.max(np.abs(step)) < tolerance:
            break

    covariance = np.zeros((len(names), len(names)))
    covariance[np.ix_(free, free)] = np.linalg.pinv(normal)
    predicted = np.array([_expected(ratings[i] - ratings[j]) for i, j in played])
    residual = float(np.sqrt(np.mean(((observed - predicted) ** 2) * weight)))
    return Field(tuple(names), ratings, covariance, observations, anchor, residual)

"""
Ratings and likelihood of superiority, fitted over the whole field (DESIGN.md §11.2.2, §11.2.3).

**The point of a rating model is that it pools.** A pairwise sign test on head-to-head results —
`LOS = Phi((W - L) / sqrt(W + L))` — needs A and C to have actually played, and learns nothing
from either of them playing B. Fitting one model over every series instead means:

  * a new policy inherits information from every game its opponents have already played, so it
    needs far fewer pairs of its own to be placed;
  * **two policies that never met still get a LOS**, inferred through common opponents. That is
    precisely what §11.2.4's transitivity assumption buys, and refusing to use it would leave the
    assumption's cost paid and its benefit unclaimed;
  * everything sits on one scale, so "how much did this iteration buy" survives the baseline being
    replaced.

The pairwise formula still has a job — §11.3 uses it to *size* a single head-to-head before it is
run — but it is not how the ladder reports.

**The model** is Bradley-Terry on the *score*. For a pair between `i` and `j` with `d = r_i - r_j`,
the expected score — a win counting one, a split a half, a loss nothing — is

    E[score to i]  =  1 / (1 + exp(-d))       =  1 / (1 + 10 ** (-elo_gap / 400))

A pair is won 2-0, split 1-1, or lost 0-2 (§11.2.1) — and **a split is not a draw**. It is one game
won each, so it scores half, and `(W + S/2) / N` over pairs is identically `(2W + S) / 2N` over
games: the plain per-game win rate. Modelling the split as a third outcome with its own parameter
invents a category the game does not have, and fitting that parameter across a field whose split
rates run from 3% to 97% moves the whole scale (§11.2.4.1). So there is no draw parameter here.

Ratings are identified only up to a constant, so one has to be pinned — and **the random bot is
the one pinned at zero**. Uniform play is the single strategy in this project guaranteed never to
change, so it anchors a scale that means the same thing in every run: zero is random, forever, and
a rating from one iteration is directly comparable with a rating from the next. Centring on the
field's mean would have moved the zero every time a policy joined.

That the anchor sits far below every comparison anyone actually makes is a real cost — §11.3
measures it, the anchor's own link needing 200 pairs where a neighbouring one needs 22 — and it is
paid deliberately. A new model is not re-based against whatever the best rung happens to be; it
joins the same scale and rates above the ones it beats.

**A rating difference means an expected win rate, and nothing else.** 400 Elo is a 90% expected
score, the ordinary convention, read directly rather than conditioned on the game being decisive.
That is the number the project is trying to measure, so it is the number the scale carries.

**Weighting is empirical, and it has to be.** Two strong bots split most of their pairs, and a split
carries no information about which is better — so a series is weighted by the *observed* variance of
its pair scores rather than by a binomial assumption. Treating 16,000 pairs as Bernoulli trials of
variance 0.25 when 13,498 of them scored exactly 0.5 would understate the evidence enormously: on a
real series that is the difference between LOS 0.97 and LOS 1.000. The empirical variance also
absorbs the negative correlation the pairing induces, which is why the pair — not the game — stays
the unit even though the score is per game.

A weak Gaussian prior on the ratings keeps the fit finite when a policy wins every pair it plays —
without it the fit is unbounded and separation is not rare on a small ladder.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from version_4.src.ladder.pairs import Series

#: Elo points per unit of natural-log rating — the usual 400-per-decade convention
ELO_SCALE = 400.0 / np.log(10.0)

#: standard deviation of the rating prior, in natural units. About 350 Elo: loose enough not to
#: shrink real differences, tight enough to keep a perfect record from running to infinity.
PRIOR_SD = 2.0

#: floor on probabilities inside the log, so a shut-out series cannot produce a NaN
FLOOR = 1e-12

#: the policy pinned at zero. Uniform play never changes, so the scale it anchors never moves.
REFERENCE = 'random'

#: floor on the **decisive** pairs a sized run must contain.
#:
#: `n ~ z^2 (1 - d) / delta^2` is a normal approximation, and at a high split rate it returns a
#: pair count small enough to break its own premise. Splits carry no information, so what the sign
#: test actually consumes is `n (1 - d)`; the LOS moves in steps of roughly `2 / sqrt(decisive)`,
#: and with only a handful of decisive pairs the value 0.95 is barely attainable at all.
#:
#: Measured, in §11.3's calibration: at 20 decisive pairs every threshold landed in band, while at
#: 3 the run was conservative at all three — not a bug, just a grid too coarse to resolve a tail.
#: Hence a floor rather than a correction.
MIN_DECISIVE = 20


@dataclass(frozen=True, slots=True)
class Ratings:
    """
    A fitted field: a rating per policy and their covariance.

    `covariance` is over the free parameters — every rating except the pinned reference — and it
    is what makes LOS available for pairs that never played.
    """

    names: tuple[str, ...]
    natural: np.ndarray
    covariance: np.ndarray

    @property
    def elo(self) -> np.ndarray:
        """
        Ratings on the familiar scale, with the **reference at exactly zero**.

        Not centred on the field's mean, which would drift every time a policy joined or left and
        so make "how much did this iteration buy" incomparable across runs (§11.2.3). Anchoring on
        a strategy that never changes fixes the scale permanently: zero is uniform play, forever.
        """
        return self.natural * ELO_SCALE

    @property
    def reference(self) -> str:
        """The policy pinned at zero — see `fit`."""
        return self.names[0]

    def expected_score(self, first: str, second: str) -> float:
        """
        The win rate `first` is predicted to take off `second`, counting a split as half.

        This is what the scale *means*: a 400-Elo lead is a 0.90 expected score, read directly and
        not conditioned on the game being decisive.
        """
        return float(1.0 / (1.0 + np.exp(-(self.natural[self.index(first)]
                                           - self.natural[self.index(second)]))))

    def index(self, name: str) -> int:
        return self.names.index(name)

    def difference(self, first: str, second: str) -> tuple[float, float]:
        """`(mean, standard deviation)` of `r_first - r_second`, in natural units."""
        i, j = self.index(first), self.index(second)
        mean = float(self.natural[i] - self.natural[j])
        gradient = np.zeros(len(self.names))
        gradient[i] += 1.0
        gradient[j] -= 1.0
        free = gradient[1:]                       # the first rating is pinned, so it has no error
        return mean, float(np.sqrt(max(free @ self.covariance @ free, 0.0)))

    def los(self, first: str, second: str) -> float:
        """
        `P(first is genuinely stronger than second)`.

        Defined for every ordered pair, whether or not the two ever played: the difference and its
        error both come from the fitted field rather than from a head-to-head tally.
        """
        mean, deviation = self.difference(first, second)
        if deviation <= 0:
            return float(mean > 0)
        return float(norm.cdf(mean / deviation))

    def los_matrix(self) -> np.ndarray:
        """`M[i, j] = P(names[i] stronger than names[j])`, with a half on the diagonal."""
        size = len(self.names)
        out = np.full((size, size), 0.5)
        for i in range(size):
            for j in range(size):
                if i != j:
                    out[i, j] = self.los(self.names[i], self.names[j])
        return out

    def table(self) -> str:
        """
        The field by rating, with each error quoted against the **next** policy down.

        Ratings are absolute — zero is the random bot — but the errors are not: the anchor has no
        error by construction, so quoting every interval against it would print a bare zero for
        the reference and understate the rest. Adjacent differences are also the comparison a
        reader actually wants, which is whether this rung really beats the one below it.
        """
        order = np.argsort(-self.elo)
        width = max(len(name) for name in self.names) + 2
        lines = [f'{"policy":<{width}}{"elo":>8}{"vs next":>9}{"LOS":>7}']
        for rank, position in enumerate(order):
            name = self.names[position]
            if rank + 1 < len(order):
                below = self.names[order[rank + 1]]
                mean, deviation = self.difference(name, below)
                gap = f'{mean * ELO_SCALE:>+8.0f}'
                confidence = f'{self.los(name, below):>7.3f}'
            else:
                gap, confidence = f'{"—":>8}', f'{"—":>7}'
            lines.append(f'{name:<{width}}{self.elo[position]:>8.0f} {gap}{confidence}')
        return '\n'.join(lines)


def _observed(rows):
    """
    Per series: the score `i` took, and the **empirical** variance of that mean.

    The variance is computed from the outcomes actually seen rather than from a binomial
    assumption, which is what keeps a series of near-certain splits from being read as thousands of
    coin flips. It also absorbs the negative correlation the pairing induces, so nothing here has
    to model it (§11.2.2).
    """
    scores = np.empty(len(rows))
    weights = np.empty(len(rows))
    for index, (_, _, wins, splits, losses) in enumerate(rows):
        pairs = wins + splits + losses
        score = (wins + 0.5 * splits) / pairs
        spread = (wins * (1.0 - score) ** 2 + splits * (0.5 - score) ** 2
                  + losses * score ** 2)
        # one pair's worth of deviation as a floor, so an all-split series stays finite rather
        # than claiming infinite precision about a difference it cannot see
        scores[index] = score
        weights[index] = pairs ** 2 / max(spread, 0.25)
    return scores, weights


def _residuals(free, rows, scores, weights):
    """Scaled residuals: the prior first, then one per series."""
    ratings = np.concatenate(([0.0], free))
    out = np.empty(len(free) + len(rows))
    out[:len(free)] = free / PRIOR_SD
    for index, (i, j, *_rest) in enumerate(rows):
        predicted = 1.0 / (1.0 + np.exp(-(ratings[i] - ratings[j])))
        out[len(free) + index] = (scores[index] - predicted) * np.sqrt(weights[index])
    return out


def _jacobian(free, rows, weights):
    """d(residual)/d(rating), which the covariance is read off."""
    ratings = np.concatenate(([0.0], free))
    out = np.zeros((len(free) + len(rows), len(free)))
    for m in range(len(free)):
        out[m, m] = 1.0 / PRIOR_SD
    for index, (i, j, *_rest) in enumerate(rows):
        predicted = 1.0 / (1.0 + np.exp(-(ratings[i] - ratings[j])))
        slope = -predicted * (1.0 - predicted) * np.sqrt(weights[index])
        if i > 0:
            out[len(free) + index, i - 1] += slope
        if j > 0:
            out[len(free) + index, j - 1] -= slope
    return out


def fit(series: list[Series], names: list[str] | None = None,
        reference: str = REFERENCE) -> Ratings:
    """
    Fit a rating per policy over every series at once.

    Args:
        series: tallies from `pairs.play_series`. The field need not have everyone play everyone —
            only be connected enough that ratings are comparable, which any chain of common
            opponents provides.
        names: the field. Inferred from `series` if absent.
        reference: the policy pinned at zero. Defaults to the **random** bot, deliberately: a
            rating scale needs an anchor that means the same thing every time it is used, and
            uniform play is the one strategy in the project guaranteed never to change. Pinning to
            whichever name came first would move the zero whenever the field was reordered, and
            centring on the field's mean would move it whenever a policy joined — either way,
            ratings from two runs could not be compared, which is most of what §11.2.3 wants them
            for.
    """
    if names is None:
        seen: list[str] = []
        for row in series:
            for name in (row.first, row.second):
                if name not in seen:
                    seen.append(name)
        names = seen
    if reference not in names:
        raise ValueError(
            f'{reference!r} is not in the field, so the ratings would have no fixed anchor and '
            f'could not be compared against any other run. Include it, or name another reference '
            f'explicitly and accept that the scale is local to this fit.'
        )
    names = [reference] + [name for name in names if name != reference]
    position = {name: index for index, name in enumerate(names)}
    rows = [(position[s.first], position[s.second], s.wins, s.splits, s.losses)
            for s in series if s.pairs]
    if not rows:
        raise ValueError('no pairs played')

    scores, weights = _observed(rows)
    outcome = least_squares(_residuals, np.zeros(len(names) - 1),
                            args=(rows, scores, weights), method='lm')

    jacobian = _jacobian(outcome.x, rows, weights)
    covariance = np.linalg.inv(jacobian.T @ jacobian)
    return Ratings(tuple(names), np.concatenate(([0.0], outcome.x)), covariance)


def direct_los(wins: int, losses: int) -> float:
    """
    The head-to-head sign test, `Phi((W - L) / sqrt(W + L))`.

    Splits cancel out of both numerator and denominator, which is what makes §11.3's pair-count
    formula invertible. This is the **sizing** tool — how many pairs a single comparison needs
    before it is run — and not how the ladder reports, because it pools nothing.
    """
    decisive = wins + losses
    if decisive == 0:
        return 0.5
    return float(norm.cdf((wins - losses) / np.sqrt(decisive)))


def pairs_needed(edge: float, split_rate: float, confidence: float = 0.95,
                 power: float | None = None, min_decisive: int = MIN_DECISIVE) -> int:
    """
    §11.3's formula: `n ~ z^2 (1 - d) / delta^2`, floored so the result stays meaningful.

    Args:
        edge: `P(win) - P(loss)` per pair.
        split_rate: the fraction of pairs that go 1-1. Higher is *cheaper*, since it enters only
            through `(1 - d)` while `edge` is already defined on the decisive outcomes.
        power: if given, size for a run that is likely to clear the threshold rather than one
            whose *expected* LOS just reaches it — about 2.3x the pairs at 80%.
        min_decisive: floor on the **decisive** pairs, not the total. See `MIN_DECISIVE`.
    """
    if edge <= 0:
        raise ValueError('edge must be positive')
    z = norm.ppf(confidence)
    if power is not None:
        z += norm.ppf(power)
    pairs = int(np.ceil(z ** 2 * (1.0 - split_rate) / edge ** 2))
    if split_rate >= 1.0:
        raise ValueError('every pair splits, so no edge is ever resolvable')
    return max(pairs, int(np.ceil(min_decisive / (1.0 - split_rate))))

"""
Rating against compute, as a curve (DESIGN.md §6, §7, M14 step 8).

§6 asks how much higher the EV model should be solved than any single band, and the answer sets
how much compute everything else is left. **It is read off a curve and not off a failed
comparison**, which is the revision §7 records: "where the ladder stops telling two rungs apart"
sounds like a property of the model and is a property of the model *and the sample size*. A budget
of 6,000 paired games puts a gap at `+/- 7` rating points and 96,000 puts it at `+/- 1.7`, so the
fidelity at which separation fails moves with how hard it was looked for.

So every rung is used at once: rating against the compute that produced it, fitted, and the
threshold read off where another doubling stops paying.

**It was pointed at the EV model's fidelity grid and there was no curve to find** (§7, measured
2026-12-08). Thirteen model rungs spanning 32x in compute landed inside a 16.5-point band, which
is narrower than the noise on the 228-pair edges that placed them: a direct 20,000-pair duel
reversed the sign of the headline gap, and the field's `residual` of 0.53 sigma had reported
nothing wrong. Separating rungs four points apart needs about 2,800 pairs an edge, or 309
core-hours over 105 edges, and two points needs seven times that. **So this module is correct and
was underfed**, which is a statement about the budget rather than about the code -- its own tests
recover a known knee from a simulated field, and that is still the thing it does.

Kept, because the question recurs and the next family is further apart: M16 rates bands against
the EV model, where §2.3's occupancy arithmetic predicts gaps an order of magnitude larger than
the ones here. **Size any such run from `ladder/size.py` and the decisive-pair rate first**, and
read `tools/duel.py` on any gap that decides something.

**The threshold is stated as a marginal return and not as a point on the curve**, because that is
the form the decision takes. "Beyond here another doubling buys less than `g` rating points" is
what M16 trades against; "the curve has flattened" is not a quantity. It also survives a change of
functional form, where a saturation parameter does not: a power law has no asymptote to take a
fraction of, and comparing one to a saturating fit through an asymptote would be comparing two
different questions.

**Several forms, compared afterwards rather than chosen in advance.** Pre-registration guards a
null test against forking paths and nothing here is testing a null, so the honest treatment of
"which curve" is to fit all of them and report the spread of the threshold across them as a second
error bar beside the statistical one. If that spread is small, the form did not matter and saying
so is a result; if it is large, no amount of choosing early would have helped.

**The ratings are correlated and that decides the weighting -- but not the way it looks.** A
field's rating covariance is nearly pure common mode (measured at 0.991 between fidelity rungs,
with identical marginals), because the loose quantity is where the whole family sits above the
anchor. A curve with a free additive constant absorbs exactly that, so **the point estimate is the
same under any weighting**: ordinary least squares, inverse-variance and full-covariance fits agree
to three decimals. What differs is the error bar, and the trap is the middle one:

| fit | spread of the estimate | error it quotes |
| --- | --- | --- |
| least squares, rescaled by residuals | 0.627 | 0.526 |
| weighted by the diagonal alone | 0.627 | **5.211** |
| weighted by the full covariance | 0.628 | 0.589 |

Weighting by each rung's own error bar mistakes a shared shift for independent scatter and invents
eight times more uncertainty in the shape than exists. So the fit here takes the covariance whole
or not at all, and `rate.Field.covariance` is what it takes.
"""
import math

import numpy as np
from scipy import optimize

#: what a solve costs at `STANDARD`, in core-seconds: a CFR iteration and a priced deal on one
#: core, which are the two things a round spends and the only two that scale.
#:
#: **`PER_STEP` is a round's step and not a bare CFR pass** (§4.2b, §4.3k). A step with a boundary
#: attached re-solves it against the refreshed belief, which costs more than the pass itself, and
#: the 0.97 s this replaces was the pass alone -- the wrong one of two numbers the design already
#: carried. Measured at `alternate`'s own boundaries rather than differenced from wall times.
#:
#: **`PER_STEP` is still the loosest number here and it matters least**, because a full-size
#: round's core-hours are overwhelmingly sweep: the grid's whole range of step counts moves a
#: model's cost by a per cent or two, which is why CFR steps are not a compute axis.
#:
#: **The window is not priced here and belongs to the run, not the round** (§4.3k). A loop builds
#: it once and every round reuses it, so a run of one round is understated and a long one is not.
PER_STEP = 3.723
PER_DEAL = 0.1066

#: the fractions of a doubling's return the threshold is reported at. Not one number, because
#: which one to spend against is the budget decision §6 says remains open
GAINS = (5.0, 2.0, 1.0)


def core_hours(rounds: int, steps: int, swept: int) -> float:
    """
    What a model cost, from the provenance every artifact carries (`model/fitted.Fitted`).

    **Both seats, every round.** A round is one solve and one sweep a seat, and `swept` counts
    deals a seat -- so the sweep term is doubled and the solve term is not. An exhaustive sweep
    stores `swept` as zero and cannot be priced this way, which is the reduced sizes' case and
    not one a fidelity grid at `STANDARD` meets.
    """
    if swept <= 0:
        raise ValueError('an exhaustive sweep records no deal count, so it cannot be priced here')
    return rounds * (steps * PER_STEP + 2 * swept * PER_DEAL) / 3600.0


def _saturating(cost, gain, scale, base):
    #: `abs`, because the fit is unbounded and a negative scale turns the exponential inside out
    #: at the first bad step. The sign is not identifiable, so taking it costs nothing
    return base + gain * (1.0 - np.exp(-cost / max(abs(scale), 1e-9)))


def _power(cost, gain, slope, base):
    return base + gain * np.power(np.maximum(cost, 1e-9), slope)


def _logarithmic(cost, gain, scale, base):
    return base + gain * np.log1p(np.maximum(cost, 0.0) / max(abs(scale), 1e-9))


#: the three shapes, each with a free additive constant -- which is what makes the weighting moot
#: for the estimate and is therefore not optional.
#:
#: **Only `saturating` can have a knee, and the other two are here to say whether it is real.** A
#: marginal return per doubling falls with compute only under an asymptote: `logarithmic` rises
#: towards a constant `gain * ln 2` and `power` grows without bound, so each would answer "keep
#: spending" at every budget. That is not a strawman -- if either describes the rungs as well as
#: the saturating fit does, then the knee is an artifact of having assumed an asymptote, and the
#: honest answer to §6 is a rate to trade against rather than a threshold to stop at. The `rmse`
#: column is what settles it
SHAPES = {'saturating': (_saturating, (40.0, 1.0, 800.0)),
          'power': (_power, (20.0, 0.3, 800.0)),
          'logarithmic': (_logarithmic, (20.0, 1.0, 800.0))}


class Curve:
    """One shape fitted to one field: what more compute bought, and where it stops paying."""

    __slots__ = ('shape', 'params', 'spread', 'costs', 'ratings', 'residual')

    def __init__(self, shape: str, params, spread, costs, ratings, residual: float):
        self.shape = shape
        self.params = np.asarray(params, dtype=np.float64)
        #: the fit's own covariance over the parameters, which `threshold` samples from
        self.spread = np.asarray(spread, dtype=np.float64)
        self.costs = np.asarray(costs, dtype=np.float64)
        self.ratings = np.asarray(ratings, dtype=np.float64)
        #: root mean square of what the curve misses, in rating points. A shape that cannot
        #: describe the rungs says so here rather than in a threshold nobody can check
        self.residual = float(residual)

    def at(self, cost) -> np.ndarray:
        """The curve's rating at `cost` core-hours."""
        return SHAPES[self.shape][0](np.asarray(cost, dtype=np.float64), *self.params)

    def per_doubling(self, cost) -> np.ndarray:
        """What doubling the compute from `cost` is worth, in rating points."""
        return self.at(np.asarray(cost, dtype=np.float64) * 2.0) - self.at(cost)

    def threshold(self, gain: float, within=(1e-3, 1e6), grid: int = 2000) -> float:
        """
        The compute beyond which a doubling never again buys `gain` rating points.

        **Scanned and not bisected, because the marginal return is not monotone across the
        shapes.** It falls with compute only under an asymptote: `logarithmic` rises towards
        `gain * ln 2` and `power` grows, so a bisection written for the saturating case would
        return a crossing that the curve comes back above. What is wanted is the *last* crossing,
        which a scan finds for any shape and a bisection finds only for one (§6.5).

        `inf` where the curve still pays `gain` at the largest compute considered, which is the
        honest answer rather than a failure: it says the rungs did not reach a knee. The low end
        where it never pays at all, which says the bar is above anything this buys.
        """
        low, high = within
        costs = np.geomspace(low, high, grid)
        paying = np.flatnonzero(self.per_doubling(costs) >= gain)
        if paying.size == 0:
            return float(low)
        if paying[-1] == grid - 1:
            return math.inf
        return float(costs[paying[-1] + 1])

    def uncertain(self, gain: float, draws: int = 400, seed: int = 0) -> tuple:
        """
        The threshold's own spread, by resampling the parameters the fit is uncertain about.

        A parametric bootstrap rather than a propagated derivative: `threshold` is a bisection
        and has no closed form to differentiate, and the distribution is skewed enough near a
        flat curve that a symmetric error bar would misdescribe it. Returns the 16th, 50th and
        84th percentiles, which are a one-sigma interval where the distribution is normal and
        remain readable where it is not.
        """
        rng = np.random.default_rng(seed)
        try:
            drawn = rng.multivariate_normal(self.params, self.spread, size=draws)
        except np.linalg.LinAlgError:
            return (math.nan, self.threshold(gain), math.nan)
        got = []
        for one in drawn:
            was, self.params = self.params, one
            try:
                got.append(self.threshold(gain))
            finally:
                self.params = was
        got = np.array([one for one in got if np.isfinite(one)], dtype=np.float64)
        if got.size < draws // 4:
            return (math.nan, self.threshold(gain), math.nan)
        return tuple(float(one) for one in np.percentile(got, (16, 50, 84)))

    def __repr__(self) -> str:
        return f'<Curve {self.shape!r} over {len(self.costs)} rung(s), {self.residual:.2f} rmse>'


def curved(costs: dict, field, shape: str, names=None) -> Curve:
    """
    Fit one shape to the rungs in `costs`, weighted by the field's full covariance.

    `costs` maps a rung's name to its core-hours; `field` is `rate.fit`'s answer. Rungs outside
    `costs` -- the anchors, and anything whose compute is not comparable -- are not fitted, but
    they are what *placed* the fitted ones, which is the whole reason the field is rated together
    and the curve is read afterwards.

    **The covariance is taken whole or not at all.** Its diagonal alone would be the common shift
    counted once per rung, which the curve's own constant already absorbs, and quoting an error
    from it overstates the shape's uncertainty by about eight times.
    """
    names = sorted(costs) if names is None else list(names)
    at = [field.names.index(one) for one in names]
    x = np.array([costs[one] for one in names], dtype=np.float64)
    y = field.ratings[np.array(at)]
    cov = field.covariance[np.ix_(at, at)]
    func, guess = SHAPES[shape]

    #: a ridge on the diagonal, because a field whose rungs are nearly perfectly correlated gives
    #: a covariance that is numerically singular -- the common mode is the whole of it
    weight = cov + np.eye(len(at)) * max(np.trace(cov) / len(at) * 1e-6, 1e-9)
    params, spread = optimize.curve_fit(func, x, y, p0=guess, sigma=weight, absolute_sigma=True,
                                        maxfev=100_000)
    missed = y - func(x, *params)
    return Curve(shape, params, spread, x, y, float(np.sqrt(np.mean(missed ** 2))))


def every(costs: dict, field, names=None) -> dict:
    """Every shape fitted to one field, so the threshold's dependence on it can be read off."""
    out = {}
    for shape in SHAPES:
        try:
            out[shape] = curved(costs, field, shape, names)
        except (RuntimeError, ValueError):
            continue
    return out


def report(fits: dict, gains=GAINS) -> str:
    """
    The thresholds, by shape and by what a doubling has to be worth. **Including the spread.**

    A single shape's threshold is a number with a hidden assumption in it; the table is what
    makes the assumption visible, and the disagreement between rows is the second error bar §7
    asks for beside the statistical one.
    """
    rows = [f'{"shape":<14}{"rmse":>7}' + ''.join(f'{f"doubling < {one:g}":>22}' for one in gains)]
    for shape, fit in sorted(fits.items()):
        cells = []
        for gain in gains:
            low, mid, high = fit.uncertain(gain)
            cells.append(f'{"inf" if math.isinf(mid) else f"{mid:.1f}":>10}'
                         f'{"" if math.isnan(low) else f" [{low:.1f},{high:.1f}]":>12}')
        rows.append(f'{shape:<14}{fit.residual:>7.2f}' + ''.join(cells))
    return '\n'.join(rows)

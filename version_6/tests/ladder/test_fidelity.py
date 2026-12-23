"""
Rating against compute, as a curve (M14 step 8, DESIGN.md §6, §7).

The thing to pin is **recovery**: given a field whose rungs really do lie on a curve with a known
knee, does the fit get the knee back, and is the error bar it quotes the error it actually has? A
threshold is a number M16 spends compute against, so an honest error on it matters as much as the
number -- and the failure mode is not a wrong answer but a confident one.

Two structural facts are pinned beside it, both measured rather than assumed in §7:

  * a rating field's covariance is nearly pure common mode, so weighting by the **diagonal** of it
    overstates the shape's uncertainty by about eight times while leaving the estimate alone;
  * the threshold is read as a marginal return, which is what lets three shapes be compared --
    a power law has no asymptote and a saturation parameter cannot be asked of it.

**The real grid could not feed any of this** (§7, measured 2026-12-08): the EV model's fidelity
rungs landed inside a band narrower than the noise that placed them, so the curve was never
fitted to data. These fields are simulated on purpose and stay that way -- what they pin is that
the machinery recovers a knee that is genuinely there, which is what makes it worth keeping for
M16's bands.
"""
import itertools
import math

import numpy as np
import pytest

from version_6.src.ladder import fidelity, rate
from version_6.src.ladder.pairs import Observation

#: a field that really is a curve: eight rungs on a saturating rise over compute, plus the two
#: anchors that place them. `SCALE` is the knee the fit has to find
LIFT, SCALE, BASE = 60.0, 2.5, 795.0
COSTS = {f'r{at:02d}': float(at) for at in range(1, 9)}
TRUE = {'uniform': 0.0, 'greedy': 744.0}
TRUE.update({name: BASE + LIFT * (1 - math.exp(-cost / SCALE)) for name, cost in COSTS.items()})


def played(rng, first: str, second: str, pairs: int) -> Observation:
    """One matchup, drawn at the score the two rungs' true ratings imply."""
    gap = TRUE[first] - TRUE[second]
    score = 1.0 / (1.0 + 10 ** (-gap / 400.0))
    #: near-identical policies on a shared deck split nearly every pair, which is most of why a
    #: paired game is worth running at all -- the shared prefix is the part that cancels
    splits = float(np.clip(0.86 - abs(gap) / 900.0, 0.02, 0.86))
    wins = np.clip((score - 0.5 * splits) / max(1 - splits, 1e-9), 0.0, 1.0)
    got = np.where(rng.random(pairs) < splits, 0.5, (rng.random(pairs) < wins).astype(float))
    return Observation(first, second, (0, 0), tuple(got), 0)


def fielded(seed: int = 0, pairs: int = 400):
    """A whole round robin, fitted, which is what `tools/rate.py` hands over."""
    rng = np.random.default_rng(seed)
    return rate.fit([played(rng, a, b, pairs)
                     for a, b in itertools.combinations(sorted(TRUE), 2)])


@pytest.fixture(scope='module')
def field():
    return fielded()


def test_a_known_knee_comes_back(field):
    """
    **The whole point.** Rungs placed on a saturating curve of known scale, rated through the
    ladder rather than handed straight to the fit, and the scale read back off the ratings.

    It goes through `rate.fit` on purpose: the ratings a real run produces are correlated and
    the fit has to survive that, which a test feeding true ratings in would never discover.
    """
    got = fidelity.curved(COSTS, field, 'saturating')
    assert got.params[1] == pytest.approx(SCALE, rel=0.35), f'scale {got.params[1]:.2f}'
    assert got.residual < 5.0, f'rmse {got.residual:.2f} rating points'


def test_the_quoted_error_is_the_error_it_has():
    """
    An error bar that does not cover is worse than none, because it will be believed.

    Ten fields drawn the same way, the scale fitted in each, and the spread of those estimates
    against what one fit says its own spread is. They have to agree to within a factor of two --
    looser than a calibration check because ten draws is a coarse estimate of a standard
    deviation, and tight enough to catch the eight-fold overstatement §7 records.
    """
    got = [fidelity.curved(COSTS, fielded(seed=one), 'saturating') for one in range(10)]
    spread = float(np.std([one.params[1] for one in got]))
    quoted = float(np.mean([math.sqrt(one.spread[1, 1]) for one in got]))
    assert 0.5 < quoted / spread < 2.0, f'quoted {quoted:.3f} against a spread of {spread:.3f}'


def test_weighting_by_the_diagonal_alone_would_have_lied(field):
    """
    **Why the covariance is taken whole** (§7). The loose quantity in a rating is where the whole
    family sits above the anchor, and a curve's own constant absorbs exactly that -- so the
    diagonal is a shared shift counted once per rung, and weighting by it invents scatter in the
    shape that is not there. Pinned as a property of the field rather than of the fit.
    """
    at = [field.names.index(one) for one in sorted(COSTS)]
    cov = field.covariance[np.ix_(at, at)]
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)

    assert corr[np.triu_indices(len(at), 1)].mean() > 0.9
    #: a gap is known far better than either rating in it, which is the same fact read the other
    #: way and the reason `rate.Field.table` prints steps rather than marginals
    names = sorted(COSTS)
    assert field.gap(names[-1], names[-2])[1] < sd.min() / 3.0


def test_the_threshold_falls_as_the_bar_rises(field):
    """
    A marginal-return threshold is monotone in the return demanded: asking a doubling to be worth
    more means stopping sooner. It is also what lets the three shapes be compared at all, since a
    power law has no asymptote to take a fraction of.
    """
    got = fidelity.curved(COSTS, field, 'saturating')
    thresholds = [got.threshold(one) for one in (5.0, 2.0, 1.0)]
    assert thresholds == sorted(thresholds)
    assert all(one > 0 for one in thresholds)


def test_a_curve_that_has_not_flattened_says_so_rather_than_guessing(field):
    """
    The two ends are answers and not failures. A bar above anything the compute buys stops at
    once; a curve still paying at the largest compute considered returns `inf`, because a number
    there would be an extrapolation presented as a measurement -- and for a threshold that sets
    M16's budget, that is the one failure nothing downstream would catch.
    """
    fits = fidelity.every(COSTS, field)
    assert fits['saturating'].threshold(1e6) == pytest.approx(1e-3), 'a bar nothing clears'
    #: a saturating curve always has a last crossing, because its return goes to zero. `inf`
    #: belongs to the shapes that never flatten, and reaching it is how they say so
    assert math.isfinite(fits['saturating'].threshold(1e-6))
    assert math.isinf(fits['power'].threshold(1.0)), 'a power law never stops paying'


def test_only_a_saturating_shape_can_have_a_knee_and_that_is_the_point(field):
    """
    **A marginal return falls with compute only under an asymptote.** `logarithmic` rises towards
    `gain * ln 2` and `power` grows without bound, so each answers "keep spending" at every
    budget -- which is why they are fitted. If either described the rungs as well as the
    saturating fit does, the knee would be an artifact of having assumed an asymptote, and §6's
    answer would be a rate to trade against rather than a threshold to stop at. The comparison is
    `rmse`, and it only means anything because these two *can* say there is no knee.
    """
    fits = fidelity.every(COSTS, field)
    rising = fits['logarithmic'].per_doubling(np.geomspace(0.1, 100.0, 20))
    assert np.all(np.diff(rising) >= -1e-9), 'a log curve pays more per doubling, not less'
    growing = fits['power'].per_doubling(np.geomspace(0.1, 100.0, 20))
    assert growing[-1] > growing[0]

    falling = fits['saturating'].per_doubling(np.geomspace(0.1, 100.0, 20))
    assert falling[-1] < falling[0], 'and only an asymptote makes a doubling worth less'


def test_eight_rungs_over_a_factor_of_eight_cannot_identify_the_shape():
    """
    **The structural uncertainty, measured rather than warned about.**

    These rungs are drawn from a saturating curve, and a logarithmic fit describes them at least
    as well -- over a span of 8 in compute with gaps known to a few rating points, the data do
    not contain the shape. So a threshold quoted from one shape is mostly that shape's
    assumption, which is why `report` prints every shape and why §7 calls the disagreement
    between them a second error bar rather than a nuisance.

    What follows for a real grid is that the rungs have to **span** compute, not merely be
    numerous: a run at a quarter the sample extends the axis downward by a factor of four and is
    worth more to this fit than four more rounds at the top would be.
    """
    fits = fidelity.every(COSTS, fielded())
    best, worst = min(one.residual for one in fits.values()), max(
        one.residual for one in fits.values())
    assert worst / best < 2.0, 'the shapes are separable here, and this test is now vacuous'


def test_every_shape_is_fitted_and_the_spread_between_them_is_visible(field):
    """
    Several forms, compared afterwards rather than chosen in advance: nothing here tests a null,
    so there are no forking paths to guard against, and the disagreement between shapes is the
    structural error bar that choosing one early would have hidden.
    """
    fits = fidelity.every(COSTS, field)
    assert set(fits) == set(fidelity.SHAPES)
    printed = fidelity.report(fits)
    for shape in fidelity.SHAPES:
        assert shape in printed
    assert 'doubling' in printed


def test_a_model_is_priced_from_the_provenance_it_carries():
    """
    `core_hours` reads `rounds`, `steps` and `swept` -- the three fields `model/fitted.py` calls
    provenance and says nothing reads. This is what reads them, and it is why they are stored.
    """
    one = fidelity.core_hours(rounds=8, steps=240, swept=200_000)
    half = fidelity.core_hours(rounds=4, steps=240, swept=200_000)
    assert one == pytest.approx(2 * half)
    #: the sweep is both seats and the solve is not, which is the one asymmetry in the pricing
    assert fidelity.core_hours(1, 0, 100) == pytest.approx(2 * 100 * fidelity.PER_DEAL / 3600)
    with pytest.raises(ValueError, match='exhaustive'):
        fidelity.core_hours(rounds=8, steps=240, swept=0)


def test_a_full_size_round_is_almost_entirely_its_sweep():
    """
    The claim `PER_STEP`'s own comment rests on, pinned rather than asserted in prose.

    It is why a constant measured to within a factor of a few is tolerable there and would not be
    in `PER_DEAL`: at the sweep size `STANDARD` runs, the solve is a rounding error on the cost,
    so the grid's whole range of step counts cannot reorder two rungs.
    """
    solve = 240 * fidelity.PER_STEP
    sweep = 2 * 200_000 * fidelity.PER_DEAL
    assert solve / (solve + sweep) < 0.05
    #: and quadrupling the steps still cannot move a model's cost by a tenth
    quadrupled = fidelity.core_hours(1, 960, 200_000)
    assert quadrupled / fidelity.core_hours(1, 240, 200_000) < 1.1

"""
A complete, monotone `W` over every live state (DESIGN.md §8.5.2).

§8.5 measures `W` by playing games, which is the right thing to audit the sweep against but the
wrong thing to *train* against: a large share of the lattice is never visited, and much of the rest
carries a handful of games. A consumer that needs `W(S)` at an arbitrary state — a discard priced
against the score, a within-hand search reading its frozen tail (§8.3) — needs a number everywhere,
and needs it to respect the two facts the measurement only satisfies up to noise: `W` rises in your
own score, falls in the opponent's.

Three steps, in this order:

  1. **fit** a logit model whose every term is antisymmetric, so §4.4's identity survives it;
  2. **shrink** the measurement toward that model by visits, `(n·p̂ + α·q) / (n + α)`, so a state
     seen forty thousand times keeps its measured value and one seen twice does not;
  3. **project** onto the monotone cone, because neither of the first two guarantees it — the
     weights vary state to state, so a well-measured state can sit below one it dominates.

**Why the model form is what it is.** The naive reading — `logit W` linear in
`(higher, diff, seat)` — cannot work, and not for want of tuning. Recording both chairs (§8.5) makes
the data exactly antisymmetric, so every term *symmetric* under the mirror is forced to zero: the
intercept and the main effect of `higher` both fit at 1e-17, leaving a model with no way to know how
much game is left, and a 10-point lead at 20-10 priced identically to one at 115-105. `higher` has
to enter through an interaction. The form used here,

    logit W  =  b0·diff/√rem  +  b1·seat/√rem  +  b2·diff  +  b3·seat  +  (free per `rem`)

treats the game as a race: a lead is worth what it is worth relative to the distance left. Every
term flips sign under the mirror, so antisymmetry is structural rather than fitted.

**But smooth is not enough near the target, and that is not a tuning problem.** Measured along the
diagonal, `W(s, s, dealer)` runs 0.80 at 104-104 down to 0.23 at 115-115 and back up to 0.63 at
119-119, against a standard error of 0.009. That is parity — how many hands remain, who deals the
last one, and the pone's priority in the award order (§3.4) — and no smooth function of the score
bends that way. So `rem` inside the endgame gets free coefficients instead of a functional form.
It is affordable because the endgame is the densest part of the measurement (§8.5.1), and it is
necessary because that is where the model is most often the only answer: of the 13,062 states thin
enough for the prior to dominate, 5,054 sit in the corner.

Monotonicity is not lost to this, and it was worth checking rather than assuming: `W` is monotone
along each axis separately even where the diagonal oscillates, with zero violations beyond three
sigma over 3,212 well-sampled adjacent pairs at `higher >= 100`. Parity lives on the diagonal,
where both scores move at once.

**What this is not.** It is not an input to the sweep, and §8.5's oracle role must not be run
through it. The sweep computes `W` everywhere on its own; auditing it against a smoothed surface
would compare it to something sharing its own smoothness assumptions, and a real disagreement in the
endgame corner is exactly what would be smoothed away first. Audit against `Empirical`, train
against `Surface`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from version_4.src.jit.isotonic import rise
from version_4.src.lattice.empirical import Empirical
from version_4.src.lattice.state import SCORES, SEAT_SLOTS
from version_4.src.rules.build import rules_build
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat

#: `rem` values given their own free coefficients — the endgame, where parity rules and no smooth
#: function of the score will do (§8.5.2). Above this the smooth terms carry it alone.
PARITY_CUT = 40

#: the smooth part: a race, where a lead is worth what it is worth against the distance left
SMOOTH_TERMS = ('diff/sqrt(rem)', 'seat/sqrt(rem)', 'diff', 'seat')

#: what each fitted coefficient multiplies, in order — named so a fit can be read, not only run
TERMS = (SMOOTH_TERMS
         + tuple(f'seat*[rem={k}]' for k in range(1, PARITY_CUT + 1))
         + tuple(f'diff*[rem={k}]' for k in range(1, PARITY_CUT + 1)))

#: states needing at least this many visits to inform the fit. Below it the logit of a rate is
#: mostly noise, and a handful of extreme states would otherwise dominate a least-squares fit.
FIT_FLOOR = 100

#: Prior strength, in visits: `alpha` games of model against `alpha` games of data is an even
#: split. Measured, not chosen — an honest half-split of the 40M-game run puts the held-out
#: optimum anywhere from 80 to 640 (a flat 0.00303-0.00306), with the endgame preferring the low
#: end and thin states the high one. 320 is the balance.
#:
#: It is **not** a constant of the problem, which is easy to assume and wrong: a model fitted on
#: more data has less estimation error of its own and so earns more trust. Measured at 160 on
#: 400k games, 320 on 4M. Re-measure it when the run grows, rather than carrying this number over.
ALPHA = 320.0

#: alternating projections onto the two monotone constraints
MAX_PASSES = 200
TOLERANCE = 1e-12

ARTIFACT = 'w_surface'


def design(hero, villain, seat_sign, cut: int = PARITY_CUT) -> np.ndarray:
    """
    The model matrix, `(..., len(TERMS))`, for any states at all.

    **Smooth early, free late.** The first four columns treat the game as a race. The rest give
    every `rem` inside the endgame its own seat and lead coefficient, because near the target `W`
    is not a smooth function of the score at all — measured along the diagonal it runs 0.80 at
    104-104 down to 0.23 at 115-115 and back to 0.63 at 119-119, against a standard error of 0.009.
    That is parity: how many hands are left, who deals the last one, and the pone's priority in the
    award order (§3.4). No function of `(diff, rem)` with a handful of smooth terms can bend that
    way, and a model that tries will be confidently wrong exactly where §8.3's within-hand search
    reads it.

    Fitting `rem` freely costs 80 coefficients and needs no theory of *why* the parity falls as it
    does. It is affordable because the endgame is the densest part of the measurement (§8.5.1), and
    it is worth it: in a thinned run it cuts corner error by half.

    Args:
        hero, villain: scores, broadcastable together.
        seat_sign: `+1` where the hero holds the deal, `-1` where they do not. Signed rather than
            one-hot because antisymmetry is a *sign flip*, and a term that cannot flip cannot be in
            this model — which is what rules out an intercept and a bare `rem` term.
    """
    hero, villain, seat_sign = np.broadcast_arrays(
        *(np.asarray(value, dtype=np.float64) for value in (hero, villain, seat_sign)))
    diff = hero - villain
    rem = TARGET - np.maximum(hero, villain)
    root = np.sqrt(rem)

    columns = [diff / root, seat_sign / root, diff, seat_sign]
    columns += [seat_sign * (rem == k) for k in range(1, cut + 1)]
    columns += [diff * (rem == k) for k in range(1, cut + 1)]
    return np.stack(columns, axis=-1)


def lattice_design() -> np.ndarray:
    """`design` evaluated at every live state, shaped `(121, 121, 2, len(TERMS))`."""
    hero, villain, slot = np.meshgrid(np.arange(SCORES), np.arange(SCORES),
                                      np.arange(len(SEAT_SLOTS)), indexing='ij')
    sign = np.where(np.asarray(SEAT_SLOTS)[slot] == Seat.DEALER, 1.0, -1.0)
    return design(hero, villain, sign)


@dataclass(frozen=True, slots=True)
class Fit:
    """The logit model, its coefficients, and how well it did where it could be checked."""

    beta: np.ndarray
    states: int
    rmse: float
    monotone: bool

    def predict(self, matrix: np.ndarray = None) -> np.ndarray:
        """`W` from the model alone, over the whole lattice unless given another design."""
        matrix = lattice_design() if matrix is None else matrix
        return 1.0 / (1.0 + np.exp(-(matrix @ self.beta)))

    def __repr__(self) -> str:
        terms = ', '.join(f'{name}={value:+.4f}' for name, value in zip(TERMS, self.beta))
        return (f'<fit on {self.states:,} states, wRMSE {self.rmse:.4f}, '
                f'{"monotone" if self.monotone else "NOT monotone"}; {terms}>')


@dataclass(frozen=True, slots=True)
class Surface:
    """`W` at every live state: measured where it was measured, modelled where it was not."""

    win: np.ndarray
    fit: Fit
    alpha: float
    measured: int
    games: int
    policy: str
    seconds: float
    build: str = field(default_factory=rules_build)

    def at(self, hero: int, villain: int, seat: Seat) -> float:
        return float(self.win[hero, villain, SEAT_SLOTS.index(seat)])

    @property
    def antisymmetry(self) -> float:
        """Largest violation of §4.4 — should be at the floating-point floor, not merely small."""
        mirror = np.transpose(self.win, (1, 0, 2))[:, :, ::-1]
        return float(np.abs(self.win + mirror - 1.0).max())

    @property
    def violations(self) -> int:
        """States where monotonicity fails. The whole point is that this is zero."""
        return int((np.diff(self.win, axis=0) < -1e-9).sum()
                   + (np.diff(self.win, axis=1) > 1e-9).sum())

    def __repr__(self) -> str:
        return (f'<W surface: {self.measured:,}/{self.win.size:,} states measured, alpha='
                f'{self.alpha:g}, {self.violations} monotonicity violations, antisymmetry '
                f'{self.antisymmetry:.1e}; opening dealer {self.at(0, 0, Seat.DEALER):.4f}>')


def fit_model(measured: Empirical, floor: int = FIT_FLOOR) -> Fit:
    """
    Weighted least squares on the logit of the measured rate.

    Weighted by `n·p̂·(1−p̂)`, the inverse variance of a logit — so a state's influence is its
    precision, not its visit count. States at exactly 0 or 1 have no finite logit and are dropped;
    with `floor` at 100 that only removes genuinely decided corners, which the model reaches by
    saturation anyway.
    """
    rate, visits = measured.win_rate, measured.visits
    usable = (visits >= floor) & (rate > 0) & (rate < 1)
    matrix = lattice_design()[usable]
    observed = np.log(rate[usable] / (1.0 - rate[usable]))
    weight = visits[usable] * rate[usable] * (1.0 - rate[usable])

    root = np.sqrt(weight)
    beta, *_ = np.linalg.lstsq(matrix * root[:, None], observed * root, rcond=None)

    predicted = 1.0 / (1.0 + np.exp(-(matrix @ beta)))
    rmse = float(np.sqrt(np.average((predicted - rate[usable]) ** 2, weights=visits[usable])))

    # recorded, not required: the free `rem` coefficients are what make the fit good in the
    # endgame and also what let it wobble there, and `monotone()` is the step that answers for it
    whole = 1.0 / (1.0 + np.exp(-(lattice_design() @ beta)))
    monotone = bool((np.diff(whole, axis=0) >= -1e-12).all()
                    and (np.diff(whole, axis=1) <= 1e-12).all())
    return Fit(beta=beta, states=int(usable.sum()), rmse=rmse, monotone=monotone)


def shrink(measured: Empirical, fit: Fit, alpha: float = ALPHA) -> np.ndarray:
    """
    `(n·p̂ + α·q) / (n + α)` — the measurement, pulled toward the model by a prior worth `α` games.

    Exact where the data is thick, the model where there is none, and graded in between. This
    preserves antisymmetry on its own: visits are mirrored by construction (§8.5) and both `p̂` and
    `q` flip, so the whole ratio does.
    """
    visits = measured.visits.astype(np.float64)
    wins = measured.wins.astype(np.float64)
    return (wins + alpha * fit.predict()) / (visits + alpha)


def monotone(win: np.ndarray, weight: np.ndarray,
             passes: int = MAX_PASSES, tolerance: float = TOLERANCE) -> np.ndarray:
    """
    Project onto the states where `W` rises in the hero's score and falls in the villain's.

    The two constraints are each convex and each solvable exactly in one PAVA sweep, but their
    intersection is not reachable in one step. Alternating between them converges to a point in
    that intersection, which is what is wanted here — a monotone estimate close to the input,
    rather than the exact metric projection, which would need a min-cost flow for a difference the
    measurement cannot resolve.

    Args:
        weight: how hard each state resists being moved. Visits plus `α`, so a state with real data
            pulls its noisy neighbours to it and not the reverse.
    """
    out = np.ascontiguousarray(win, dtype=np.float64)
    weight = np.ascontiguousarray(weight, dtype=np.float64)
    slots = out.shape[2]

    for _ in range(passes):
        before = out.copy()
        for slot in range(slots):
            # rising in the hero's score: rows are villain scores, sweeping the hero axis
            plane = np.ascontiguousarray(out[:, :, slot].T)
            rise(plane, np.ascontiguousarray(weight[:, :, slot].T))
            out[:, :, slot] = plane.T

            # falling in the villain's score is the same fit read backwards
            plane = np.ascontiguousarray(out[:, ::-1, slot])
            rise(plane, np.ascontiguousarray(weight[:, ::-1, slot]))
            out[:, :, slot] = plane[:, ::-1]

        if np.abs(out - before).max() < tolerance:
            break
    return out


def symmetrize(win: np.ndarray) -> np.ndarray:
    """
    Restore §4.4 exactly by averaging the surface with its own mirror.

    The projection above sweeps the two axes in a fixed order, which is not equivariant under the
    mirror, so it can leave the identity off by a rounding. Averaging fixes it and cannot undo the
    monotonicity: the mirror of a monotone surface is monotone in the same sense, and the mean of
    two monotone surfaces is monotone.
    """
    mirror = np.transpose(win, (1, 0, 2))[:, :, ::-1]
    return 0.5 * (win + (1.0 - mirror))


def build(measured: Empirical, alpha: float = ALPHA, floor: int = FIT_FLOOR) -> Surface:
    """Fit, shrink, project, symmetrize — §8.5.2 end to end."""
    started = time.perf_counter()
    fit = fit_model(measured, floor=floor)
    blended = shrink(measured, fit, alpha=alpha)
    weight = measured.visits.astype(np.float64) + alpha
    win = symmetrize(monotone(blended, weight))
    return Surface(win=win, fit=fit, alpha=alpha,
                   measured=int((measured.visits > 0).sum()), games=measured.games,
                   policy=measured.policy, seconds=time.perf_counter() - started)


def save(surface: Surface, path) -> None:
    np.savez_compressed(path, win=surface.win, beta=surface.fit.beta,
                        states=surface.fit.states, rmse=surface.fit.rmse,
                        fit_monotone=surface.fit.monotone, alpha=surface.alpha,
                        measured=surface.measured, games=surface.games,
                        policy=surface.policy, seconds=surface.seconds, build=surface.build)


def load(path) -> Surface:
    with np.load(path, allow_pickle=False) as data:
        fit = Fit(beta=data['beta'], states=int(data['states']), rmse=float(data['rmse']),
                  monotone=bool(data['fit_monotone']))
        return Surface(win=data['win'], fit=fit, alpha=float(data['alpha']),
                       measured=int(data['measured']), games=int(data['games']),
                       policy=str(data['policy']), seconds=float(data['seconds']),
                       build=str(data['build']))

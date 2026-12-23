"""
The outer fixed point that couples the two stages (DESIGN.md §4).

What you keep depends on how pegging pays, and how pegging pays depends on what both players
keep. Neither stage can be solved first, so they are alternated:

    stage 1 solves discards given `peg_ev`      ->  keep_dist, keep_discard_dist, p_flush
    stage 2 trains and prices pegging on those  ->  peg_ev
    damp, measure, tighten the tolerances, repeat

Three things here are not just wiring, and each exists because a naive loop gets them wrong:

  * **tolerances scale with the noise in each stage's inputs** (§4.3). Driving stage 1 to a
    1e-6 fixed point against a `peg_ev` accurate to ±0.4 points is wasted work, and worse than
    wasted — the annealing hardens a policy around numbers that are about to move.
  * **what stage 1 needs is the accuracy of *differences*** between the keeps reachable from
    one hand, not of the levels. A bias shared by all 1,820 cells shifts every option in a node
    equally and changes no decision.
  * **drift is noise-corrected** (§4.5). `peg_ev` is a Monte-Carlo estimate, so a raw
    ‖Δ‖ measures sampling noise plus policy change and bottoms out looking like a stalled loop.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from version_3.src.core import cards
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS
from version_3.src.stage1_discard import nodes as nodes_module
from version_3.src.stage1_discard import solver as stage1_solver
from version_3.src.stage2_pegging import env, evaluate, learner
from version_3.src.stage2_pegging import policy as policy_module

#: damping on `peg_ev`. This is the weight on the NEW estimate, so **smaller means more
#: damping** — §4.4's remedy for a non-contracting loop is to lower it, not raise it.
ALPHA = 0.4

#: starting tolerance, points per hand. Loose on purpose: at iteration 0 `peg_ev` is zero, so
#: there is nothing to resolve finely against.
TOL_START = 0.25
TOL_FLOOR = 0.01

#: "resolve about 3x finer than your input noise, and no finer" (§4.3)
BETA = 0.3

#: §4.3: the softmax temperature is scheduled *from the tolerance*, not from an iteration
#: counter. It must also carry across outer iterations — restarting it each pass re-randomizes
#: the policy the previous pass sharpened, and because `peg_ev` widens the spread of a node's
#: EVs, a fixed low temperature mixes progressively *more* as the loop runs.
TAU_SCALE = 0.25

#: episodes at `TOL_START`; the budget scales as tol^-2 because Monte Carlo does
BASE_EPISODES = 60_000
MAX_EPISODES = 600_000

#: A contraction ratio this close to 1, sustained this many iterations, means the loop has
#: stopped converging rather than that it is converging slowly — each pass moves as far as the
#: last, which is what resampling noise looks like.
PLATEAU_RHO = 0.93
PLATEAU_WINDOW = 4


@dataclass
class OuterStep:
    """One turn of the loop, with everything §4.4 needs to judge it."""
    index: int
    seconds: float
    tol_1: float
    tol_2: float
    episodes: int
    stage1_iterations: int
    delta_1: dict
    #: **stage 1's** discard softmax temperature, `TAU_SCALE / tol_1`, annealed inside the solve
    #: as `tau + i`. Not the pegging temperature — those are `peg_temperature` (exploration) and
    #: `serve_temperature` (exploitation), which §6.9.7 shows are separate knobs and neither of
    #: which appears in this record. A bare `tau` column was read as the pegging one more than
    #: once.
    stage1_temperature: float
    keep_drift: float
    peg_drift: float            # weighted L2 between successive peg_ev
    peg_noise: float            # the level below which drift is just resampling
    within_node_se: float       # §4.3's input error for stage 1
    contraction: float          # rho
    remaining: float            # rho/(1-rho) * drift, if contracting
    #: δ₂ per seat, when `delta_two_limit` asked for it. The loop's own diagnostics measure
    #: whether it has stopped *moving*; this measures whether it is any *good*, and §9.5 is
    #: explicit that those are different questions.
    delta_2: dict = field(default_factory=dict)

    @property
    def gap_2(self) -> float:
        return sum(self.delta_2.values()) if self.delta_2 else float('nan')

    @property
    def gap_1(self) -> float:
        return sum(self.delta_1[seat].total for seat in SEATS)

    @property
    def gap_1_stale(self) -> float:
        """
        The part of δ₁ that is genuine non-convergence.

        §4.3 stops on this rather than on the total, because the rest is `mixing` — the price
        of the softmax deliberately randomizing at the current temperature, which never falls
        below a floor set by τ and would make the convergence test unsatisfiable.
        """
        return sum(self.delta_1[seat].stale for seat in SEATS)

    @property
    def gap_1_mixing(self) -> float:
        return sum(self.delta_1[seat].mixing for seat in SEATS)

    @property
    def at_noise_floor(self) -> bool:
        return self.peg_drift <= self.peg_noise

    def describe(self) -> str:
        contraction = f'{self.contraction:5.2f}' if np.isfinite(self.contraction) else '    -'
        remaining = f'{self.remaining:7.4f}' if np.isfinite(self.remaining) else '      -'
        return (
            f'{self.index:>3}  {self.seconds:5.0f}s  tol1 {self.tol_1:.3f} tol2 {self.tol_2:.3f}  '
            f'eps {self.episodes:>7,}  s1tau {self.stage1_temperature:5.1f}  '
            f'd1 {self.gap_1_stale:.4f}+{self.gap_1_mixing:.4f}mix  '
            f'keep drift {self.keep_drift:.2e}  peg drift {self.peg_drift:.4f}'
            f'{" (noise)" if self.at_noise_floor else "        "}  '
            f'rho {contraction}  left {remaining}'
            + (f'  d2 {self.gap_2:.4f}' if self.delta_2 else '')
        )


@dataclass
class PipelineResult:
    history: list[OuterStep] = field(default_factory=list)
    peg_ev: np.ndarray = None
    peg_table: evaluate.PegEvTable = None
    peg_policy: object = None
    #: the compiled table behind `peg_policy`, when `fast_trainer` built it
    peg_table_flat: object = None
    stage1: 'stage1_solver.Stage1Result' = None
    converged: bool = False
    stopped_on: str = 'iteration limit'

    def describe(self) -> str:
        return '\n'.join(
            ['  k   time  tolerances        episodes  s1tau    d1 stale+mixing   drift'] +
            [step.describe() for step in self.history] +
            [f'converged: {self.converged} ({self.stopped_on})']
        )


def episodes_for(tol: float) -> int:
    """
    Monte Carlo, so halving the tolerance costs four times the episodes (§4.3).

    That quadratic is the binding constraint on the whole loop, which is why `TOL_FLOOR` should
    never be set below what the budget can actually buy.
    """
    scale = (TOL_START / max(tol, 1e-9)) ** 2
    return int(min(BASE_EPISODES * scale, MAX_EPISODES))


def stage1_iterations_for(tol: float) -> int:
    """Stage 1 contracts geometrically, so its budget grows like log(1/tol)."""
    return int(np.clip(round(4 + 3 * np.log10(TOL_START / max(tol, 1e-9))), 4, 20))


def weighted_drift(before: np.ndarray, after: np.ndarray, keep_dist: np.ndarray) -> float:
    """
    How far `peg_ev` moved, weighted by how often each keep actually occurs.

    One definition, used for both the drift and the noise floor it is compared against. They
    were briefly computed differently — a weighted L2 against an unweighted RMS — which made
    the comparison meaningless and the convergence test unfireable.
    """
    weights = keep_dist / keep_dist.sum(axis=0, keepdims=True)
    return float(np.sqrt((weights * (after - before).astype(np.float64) ** 2).sum()))


def crn_noise_floor(sampler: env.DealSampler, policy, episodes: int, deal_seed: int,
                    keep_dist: np.ndarray, alpha: float) -> float:
    """
    How much `peg_ev` moves between two evaluations that change *nothing but the dice*.

    §4.5's noise floor, calibrated rather than bounded. The obvious estimate — twice the
    per-cell variance — assumes the two evaluations are independent, but common random numbers
    make them share every deal, so the difference is far quieter than that bound and the loop
    would keep chasing drift that is only resampling.

    Measured on the same footing as the drift it will be compared against: same weighting, and
    scaled by the damping, since the loop only ever moves `alpha` of the way.
    """
    first = evaluate.estimate_peg_ev(sampler, policy, episodes,
                                     deal_seed=deal_seed, play_seed=deal_seed + 101)
    second = evaluate.estimate_peg_ev(sampler, policy, episodes,
                                      deal_seed=deal_seed, play_seed=deal_seed + 202)
    return alpha * weighted_drift(first.values, second.values, keep_dist)


def within_node_stderr(nodes: nodes_module.DiscardNodes, table: evaluate.PegEvTable,
                       node_weight: np.ndarray, sample: int = 20_000,
                       seed: int = 0) -> float:
    """
    §4.3's input error for stage 1: the error on *differences* between the keeps one hand can
    reach, not on the levels.

    A discard node only ever compares its own 15 options, so a bias shared by all 1,820 cells
    shifts every option equally and changes no decision. Two independent cells with standard
    error `s` give a difference with error `s*sqrt(2)`; common random numbers make the cells
    positively correlated, so this is an upper bound, which is the safe direction for a
    tolerance.
    """
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(nodes), size=min(sample, len(nodes)),
                        p=node_weight / node_weight.sum(), replace=True)
    per_seat = []
    for seat in SEATS:
        errors = table.stderr[nodes.keep_combo_index[picked], seat]
        errors = np.where(np.isfinite(errors), errors, 0.0)
        per_seat.append(float(np.sqrt(2.0) * errors.mean()))
    return max(per_seat)


def run(nodes: nodes_module.DiscardNodes = None, iterations: int = 8, alpha: float = ALPHA,
        deal_seed: int = 12345, verbose: bool = True,
        target_gap: float = 0.02, episodes: int = None, ev_episodes: int = None,
        fast_trainer: bool = False, peg_temperature: float = 1.0,
        serve_temperature=None, delta_two_limit: int = 0,
        delta_two_workers: int = 6) -> PipelineResult:
    """
    Alternate the two stages until the loop stops moving.

    Args:
        deal_seed: §4.5's common random numbers. Every `peg_ev` evaluation uses the same deals,
            so successive estimates differ because the policy changed rather than because the
            cards did — without which the drift measured below is mostly resampling noise.
        episodes: a fixed stage-2 budget, overriding the tolerance-derived one. The schedule in
            `episodes_for` exists to avoid over-training against a noisy `peg_ev`; pinning the
            budget instead makes successive iterations comparable, which is what a drift study
            wants.
        ev_episodes: hands used to *price* the keeps, as distinct from the hands used to train.
            They are different quantities and pinning them together is a trap: `estimate_peg_ev`
            is an interpreted loop filling 1,820x2 cells, so a training budget of 2^25 handed to
            it would run for hours to estimate numbers that settle in a few hundred thousand.
            Defaults to the tolerance-derived budget.
        fast_trainer: train through `fast.train_table_parallel` (§10.7) rather than
            `learner.train`. At 2^25 episodes that is the difference between about twelve
            seconds and thirty-six minutes an iteration, so it is what makes a budget this size
            a prototype rather than an overnight run. The table is carried across iterations, so
            the warm start is preserved exactly as the interpreted path preserves it.
        peg_temperature: sharpness the pegging policy is **trained** at. The stored 1.0 was
            never tuned and §6.9 measured 7 as far better; leaving it at 1.0 prices stage 1
            against a policy nobody would play.
        serve_temperature: sharpness it is **served** at, defaulting to the training value.
            §6.9.7 measured these as different jobs with different optima — training governs
            exploration and a grid sharper than 7 costs 13% of the table's information sets,
            while serving governs exploitation and wants 10–20 by seat and card. Tying them
            was free at τ = 7 and stops being free above it.
        delta_two_limit: measure δ₂ each iteration over this many enumerated holdings a seat
            (§6.9.3), 0 to skip. Expensive, and the only thing here that says whether the fixed
            point is any good rather than merely stationary.
    """
    nodes = nodes_module.load_nodes(verbose=False) if nodes is None else nodes
    solver = stage1_solver.DiscardSolver(nodes)
    node_weight = solver.node_weight

    result = PipelineResult()
    peg_ev = np.zeros((cards.NUM_RANK_COMBOS, 2), dtype=np.float32)
    served_at = peg_temperature if serve_temperature is None else serve_temperature
    peg_policy = policy_module.TabularPolicy(
        temperature=peg_temperature if np.isscalar(served_at) else peg_temperature)
    peg_table_flat = None                       # carried across iterations by the fast trainer

    tol_1 = tol_2 = TOL_START
    previous_keep = None
    previous_drift = np.nan
    warm_dist = None
    noise_floor = None
    calibrated_at = None

    for index in range(iterations):
        started = time.perf_counter()

        # ---- stage 1: discards, given the current pegging valuation
        # §4.3: τ is set from the tolerance and carries across outer iterations, so the policy
        # keeps sharpening instead of being re-softened every pass
        tau = TAU_SCALE / tol_1
        solved = solver.solve(
            peg_ev=peg_ev, iterations=stage1_iterations_for(tol_1), tol=tol_1,
            temperature=lambda i, base=tau: base + i,
            verbose=False, initial_dist=warm_dist,
        )
        warm_dist = solved.discard_dist

        keep_drift = (
            float(np.abs(solved.keep_dist - previous_keep).sum()) if previous_keep is not None
            else float('inf')
        )
        previous_keep = solved.keep_dist.copy()

        # ---- stage 2: train on those priors, then price the keeps
        sampler = env.DealSampler(
            solved.keep_dist, solved.p_flush,
            keep_discard_dist=solved.keep_discard_dist,
        )
        budget = episodes if episodes else episodes_for(tol_2)
        if fast_trainer:
            from version_3.src.stage2_pegging import fast

            peg_table_flat = fast.train_table_parallel(
                {'keep_dist': solved.keep_dist, 'p_flush': solved.p_flush,
                 'keep_discard_dist': solved.keep_discard_dist},
                budget, workers=10, rounds=max(1, budget // (1 << 24)),
                seed=deal_seed + index, temperature=peg_temperature,
                table=peg_table_flat)
            # trained at one sharpness, served at another — §6.9.7
            peg_policy = fast.FlatPolicy(peg_table_flat, temperature=served_at)
        else:
            peg_policy, _ = learner.train(
                sampler, budget, peg_policy, rng=np.random.default_rng(deal_seed + index),
            )
        ev_budget = ev_episodes if ev_episodes else episodes_for(tol_2)
        table = evaluate.estimate_peg_ev(
            sampler, peg_policy, episodes=ev_budget, deal_seed=deal_seed,
            play_seed=deal_seed + 1,
        )
        evaluate.check_invariants(table)

        # ---- damp, and measure how far it moved (§4.4, §4.5)
        updated = (1.0 - alpha) * peg_ev + alpha * table.values
        peg_drift = weighted_drift(peg_ev, updated, solved.keep_dist)
        if noise_floor is None or ev_budget != calibrated_at:
            # recalibrate whenever the episode budget changes: more episodes means a quieter
            # floor, and comparing today's drift to a floor measured at a different budget is
            # the same category of mistake as comparing different weightings
            noise_floor = crn_noise_floor(
                sampler, peg_policy, ev_budget, deal_seed, solved.keep_dist, alpha)
            calibrated_at = ev_budget
        peg_noise = noise_floor
        peg_ev = updated.astype(np.float32)

        contraction = peg_drift / previous_drift if previous_drift > 0 else float('nan')
        remaining = (
            contraction / (1.0 - contraction) * peg_drift
            if np.isfinite(contraction) and contraction < 1.0 else float('inf')
        )
        previous_drift = peg_drift

        # ---- tighten for the next turn (§4.3)
        #
        # Monotone, and that is not cosmetic. Letting a tolerance loosen again closes a feedback
        # loop: a large keep drift loosens tol_2, which cuts the episode budget, which makes
        # peg_ev noisier, which loosens tol_1, which lowers the temperature, which re-softens
        # the discard policy, which enlarges the keep drift. Measured, that cycle made the loop
        # oscillate indefinitely with tau bouncing between 0.7 and 2.5 and delta_1's stale part
        # going negative — the signature of scoring a softer softmax against a policy that was
        # sharpened at a higher temperature.
        error = within_node_stderr(nodes, table, node_weight)
        tol_1 = min(tol_1, max(TOL_FLOOR, BETA * max(error, peg_drift)))
        if np.isfinite(keep_drift):
            tol_2 = min(tol_2, max(TOL_FLOOR, BETA * keep_drift))

        # ---- how exploitable the policy actually is, which the loop's own diagnostics do
        # not measure. Held-out is meaningless here — the holdings are enumerated, so this is
        # the exact expectation over whichever share of the prior `delta_two_limit` covers.
        gaps_2 = {}
        if delta_two_limit:
            from version_3.src.stage2_pegging import best_response as best_response_module

            for seat in SEATS:
                seat_specs, seat_weights = best_response_module.enumerate_specs(
                    solved.keep_dist, seat, solved.p_flush, solved.keep_discard_dist,
                    limit=delta_two_limit)
                gaps_2[seat] = best_response_module.best_response(
                    peg_policy, solved.keep_dist, seat, p_flush=solved.p_flush,
                    keep_discard_dist=solved.keep_discard_dist, specs=seat_specs,
                    weights=seat_weights, workers=delta_two_workers).delta

        step = OuterStep(
            index=index, seconds=time.perf_counter() - started, tol_1=tol_1, tol_2=tol_2,
            episodes=budget, stage1_iterations=solved.iterations, delta_1=solved.gaps,
            stage1_temperature=tau,
            keep_drift=keep_drift, peg_drift=peg_drift, peg_noise=peg_noise,
            within_node_se=error, contraction=contraction, remaining=remaining,
            delta_2=gaps_2,
        )
        result.history.append(step)
        if verbose:
            print(step.describe())

        # ---- stop when there is nothing left to resolve above the noise (§4.4)
        #
        # Two ways to be done, and the second matters as much as the first. Either the drift has
        # fallen under the calibrated floor, or it has simply stopped falling: a contraction
        # ratio sitting at 1 across several iterations means each pass moves as far as the last,
        # which is what resampling noise looks like and what genuine progress does not.
        recent = [entry.contraction for entry in result.history[-PLATEAU_WINDOW:]]
        plateaued = (
            len(recent) >= PLATEAU_WINDOW
            and all(np.isfinite(rho) and rho > PLATEAU_RHO for rho in recent)
        )
        if index > 1 and step.gap_1_stale < target_gap and (step.at_noise_floor or plateaued):
            result.converged = True
            result.stopped_on = 'noise floor' if step.at_noise_floor else 'drift plateau'
            break

    result.peg_table_flat = peg_table_flat
    result.peg_ev = peg_ev
    result.peg_table = table
    result.peg_policy = peg_policy
    result.stage1 = solved
    return result


if __name__ == '__main__':
    outcome = run()
    print()
    print(outcome.describe())

    resources = stage1_solver.SOLUTION_CACHE.parent
    stage1_solver.save_solution(outcome.stage1)
    evaluate.save_peg_ev(outcome.peg_table, resources / evaluate.CACHE_NAME)
    # the pegging policy is the expensive artefact of the whole loop; storing it means the
    # ladder, delta_2 and the GUI load it instead of retraining from scratch
    policy_module.save_policy(outcome.peg_policy, resources / policy_module.CACHE_NAME)
    print(f'\nsaved stage-1 solution, peg_ev and the pegging policy to {resources}')
    print(f'  policy fingerprint {policy_module.policy_fingerprint(outcome.peg_policy)}')

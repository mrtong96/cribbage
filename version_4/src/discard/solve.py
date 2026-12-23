"""
Stage 1: the discard fixed point (DESIGN.md §6.3).

Three of a discard's four terms can be priced outright — what the keep shows, what it is worth to
peg, and his heels. The fourth cannot. **The crib holds two cards from each player**, so what a
throw is worth to me depends on what my opponent throws, which depends on what they expect from me.
That circularity is the whole of stage 1.

It is resolved by **logit fictitious play**: each seat best-responds to a running average of the
other's throw distribution, softened by a temperature, until neither moves. Two details matter more
than they look:

  * **each seat responds to the *other* seat's distribution.** Writing both seats into one shared
    distribution makes the dealer best-respond to something half its own, which is a different
    fixed point and a wrong one;
  * **the response is to the running average, not the last iterate.** Responding to the last
    iterate is best-response dynamics, which oscillates; averaging is what makes it converge.

**The gap is free, so it is always reported.** A discard best response *is* the maximum over the
fifteen options a pass already prices, so the exploitability of the current policy costs nothing to
compute. It is split in two (§4.6):

  * **mixing** — the price of deliberately randomising at this temperature. Real, but chosen;
  * **stale** — everything else, which is genuine non-convergence.

Only `stale` measures the solve. Mixing never falls below the temperature's own cost, so a
convergence test on the total would never terminate, and a solver reporting only the total looks
stuck when it is finished.

**Temperature is standard here** (§11.1): larger flattens, and the schedule *cools* toward greedy.
v3's schedule was written as a sharpness — the same number used as a multiplier rather than a
divisor, so it ran the other way. The behaviour is unchanged and the convention is not, which
matters because `Policy` elsewhere in v4 reads temperature the standard way (§7.5).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from version_4.src.discard.classes import CLASS_SIZE, NUM_CLASSES, availability, blocker_counts
from version_4.src.discard.crib import crib_ev
from version_4.src.discard.nodes import Nodes, THROWS, nodes
from version_4.src.rules.limits import all_keeps
from version_4.src.rules.seats import Seat

#: nodes priced per pass; large enough to amortise numpy, small enough that the blocker
#: temporaries stay in cache
CHUNK = 8192

#: keeps the stage-2 model is keyed by (§7.1.1)
NUM_KEEPS = len(all_keeps())

#: the two seats, and their slot in every per-seat array. `Seat` refuses to be an index (§4.2), so
#: the mapping is written down once here rather than inferred at each use.
SLOT: dict[Seat, int] = {Seat.PONE: 0, Seat.DEALER: 1}

#: the crib is the dealer's; the pone concedes it
SIGN: dict[Seat, float] = {Seat.PONE: -1.0, Seat.DEALER: 1.0}


def cooling(iteration: int) -> float:
    """
    The annealing schedule, in **standard** temperature (§11.1): hot first, then cold.

    Starts near uniform so early iterations explore the whole option set, and cools toward greedy
    so the fixed point it settles on is one a serving policy would actually play. Unchanged in form
    from v3 and retuned to the standard convention (§6.3).
    """
    return 1.0 / (1.0 + iteration)


@dataclass(frozen=True, slots=True)
class Gap:
    """`δ_discard` for one seat, in points per hand (§4.5)."""

    total: float
    mixing: float

    @property
    def stale(self) -> float:
        """The part that is not the temperature's doing — the one convergence is judged on."""
        return self.total - self.mixing

    def __str__(self) -> str:
        return f'δ={self.total:.5f} (mixing {self.mixing:.5f}, stale {self.stale:.5f})'


@dataclass(slots=True)
class Result:
    """A solved stage 1, and everything downstream reads from it."""

    weights: np.ndarray          # (2, N, 15) float32 — the policy
    throw_dist: np.ndarray       # (2, 169)   float64 — induced marginal over throw classes
    keep_dist: np.ndarray        # (1820, 2)  float64 — the stage-2 prior
    keep_flush: np.ndarray       # (1820, 2)  float64 — P(keep is a flush | keep class)
    node_gap: np.ndarray         # (2, N)     float32 — the gap before node weighting
    gaps: dict[Seat, Gap] = field(default_factory=dict)
    iterations: int = 0
    history: list[dict] = field(default_factory=list)

    @property
    def stale(self) -> float:
        """The worse seat's stale gap — what §18.2's acceptance is read against."""
        return max(gap.stale for gap in self.gaps.values())


class DiscardSolver:
    """Logit fictitious play over the 169 throw classes."""

    def __init__(self, table: Nodes = None, chunk: int = CHUNK):
        self.nodes = table if table is not None else nodes()
        self.chunk = chunk
        self.crib = crib_ev()
        # contiguous with the class axis last, so the per-chunk matrix multiply does not copy
        self.crib_t = np.ascontiguousarray(self.crib.T)
        self.sizes = CLASS_SIZE.astype(np.float32)

        weight = self.nodes.weight.astype(np.float64)
        self.node_weight = weight / weight.sum()

        count = len(self.nodes)
        uniform = np.full((count, len(THROWS)), 1.0 / len(THROWS), dtype=np.float32)
        self.weights = np.stack([uniform, uniform.copy()])
        self.node_gap = np.zeros((2, count), dtype=np.float32)

    # ------------------------------------------------------------------ one pass

    def blockers(self, lo: int, hi: int) -> np.ndarray:
        """
        Opponent throw classes still available to nodes `[lo, hi)`.

        Depends only on the six cards a node holds — not on the seat, the opponent's distribution
        or `peg_ev` — so a pass computes it once and both seats share it. §6.3 calls this the most
        expensive part of a stage-1 iteration, which is what makes the sharing worth the plumbing.
        """
        return blocker_counts(availability(self.nodes.cards[lo:hi].astype(np.int64)))

    def values(self, lo: int, hi: int, seat: Seat, opponent: np.ndarray,
               peg_ev: np.ndarray, blockers: np.ndarray = None) -> np.ndarray:
        """
        What all fifteen throws are worth to `seat`, for nodes `[lo, hi)`.

        The four terms of §6.3: the keep's show value, the crib, his heels, and the keep's pegging
        value. The crib and heels carry the seat's sign — the dealer scores both, the pone concedes
        both — which is the one place a discard's value is not symmetric between seats.
        """
        table = self.nodes
        if blockers is None:
            blockers = self.blockers(lo, hi)

        # what the opponent can still be throwing, given the six cards we can see. A class is
        # scaled by the fraction of its pairs that survive, then renormalised.
        reweighted = opponent.astype(np.float32) * blockers / self.sizes
        reweighted /= reweighted.sum(axis=1, keepdims=True)

        classes = table.throw_class[lo:hi].astype(np.intp)
        crib = np.take_along_axis(reweighted @ self.crib_t, classes, axis=1)

        sign = SIGN[seat]
        return (table.keep_show[lo:hi]
                + sign * crib
                + sign * table.heels[lo:hi, None]
                + peg_ev[table.keep_index[lo:hi].astype(np.intp), SLOT[seat]])

    def iterate(self, opponents: np.ndarray, peg_ev: np.ndarray,
                temperature: float) -> tuple[np.ndarray, np.ndarray, dict[Seat, Gap]]:
        """
        One logit best response for **both** seats, against a frozen snapshot of the other.

        Both are done in a single sweep so the blocker computation is shared. They are independent
        within an iteration: neither reads the other's new weights.
        """
        table = self.nodes
        updated = np.empty_like(self.weights)
        induced = np.zeros((2, NUM_CLASSES), dtype=np.float64)
        running = {seat: [0.0, 0.0] for seat in Seat}

        for lo in range(0, len(table), self.chunk):
            hi = min(lo + self.chunk, len(table))
            shared = self.blockers(lo, hi)
            weight = self.node_weight[lo:hi]
            classes = table.throw_class[lo:hi].ravel()

            for seat in Seat:
                slot = SLOT[seat]
                value = self.values(lo, hi, seat, opponents[slot], peg_ev, blockers=shared)
                best = value.max(axis=1)

                # the gap against the policy actually being played
                played = self.weights[slot][lo:hi]
                gap = best - np.einsum('nd,nd->n', played, value)
                self.node_gap[slot][lo:hi] = gap
                running[seat][0] += float(weight @ gap)

                # standard temperature: divide, and shift by the row max before exponentiating
                served = np.exp((value - best[:, None]).astype(np.float64) / temperature)
                served /= served.sum(axis=1, keepdims=True)
                running[seat][1] += float(weight @ (best - np.einsum('nd,nd->n', served, value)))

                updated[slot][lo:hi] = served
                induced[slot] += np.bincount(classes, weights=(served * weight[:, None]).ravel(),
                                             minlength=NUM_CLASSES)

        induced /= induced.sum(axis=1, keepdims=True)
        return updated, induced, {seat: Gap(total, mixing)
                                  for seat, (total, mixing) in running.items()}

    # ------------------------------------------------------------------ the fixed point

    def solve(self, peg_ev: np.ndarray = None, iterations: int = 12, tolerance: float = 1e-4,
              schedule=cooling, verbose: bool = True,
              initial: np.ndarray = None) -> Result:
        """
        Args:
            peg_ev: `(1820, 2)` value of each keep in the play. Zeros until stage 2 exists, which
                is the state M4 runs in — the fixed point is still a fixed point, it is just
                pricing a hand that never pegs.
            initial: `(2, 169)` throw marginals to start from. The outer loop passes the previous
                iteration's answer: `peg_ev` moves a little between iterations, so the fixed point
                moves a little too, and restarting from uniform would discard a solve that is
                already nearly right.
        """
        if peg_ev is None:
            peg_ev = np.zeros((NUM_KEEPS, 2), dtype=np.float32)

        if initial is None:
            # the blocker-free prior: every physical pair equally likely
            prior = CLASS_SIZE / CLASS_SIZE.sum()
            distribution = np.stack([prior.copy(), prior.copy()])
        else:
            distribution = np.array(initial, dtype=np.float64, copy=True)
        averaged = distribution.copy()

        gaps: dict[Seat, Gap] = {}
        history: list[dict] = []
        done = 0

        for iteration in range(iterations):
            temperature = schedule(iteration)
            started = time.perf_counter()

            # each seat responds to the *other* seat's averaged distribution
            weights, induced, gaps = self.iterate(averaged[::-1], peg_ev, temperature)
            drift = 0.0
            for seat in Seat:
                slot = SLOT[seat]
                self.weights[slot] = weights[slot]
                drift = max(drift, float(np.abs(induced[slot] - distribution[slot]).sum()))
                distribution[slot] = induced[slot]

            # fictitious play: the average, not the last iterate
            averaged += (distribution - averaged) / (iteration + 1)

            stale = max(gap.stale for gap in gaps.values())
            history.append({'iteration': iteration, 'temperature': temperature, 'drift': drift,
                            'stale': stale,
                            'total': sum(gap.total for gap in gaps.values())})
            done = iteration + 1

            if verbose:
                print(f'  iter {iteration:2d}  T={temperature:5.3f}  drift={drift:.2e}  '
                      f'pone {gaps[Seat.PONE]}  dealer {gaps[Seat.DEALER]}  '
                      f'({time.perf_counter() - started:.0f}s)')

            # stop on the stale part: mixing is the temperature's doing and never falls below it
            if stale < tolerance and drift < tolerance:
                break

        keep_dist, keep_flush = self.keep_distribution()
        return Result(weights=self.weights, throw_dist=distribution, keep_dist=keep_dist,
                      keep_flush=keep_flush, node_gap=self.node_gap, gaps=gaps,
                      iterations=done, history=history)

    # ------------------------------------------------------------------ outputs

    def keep_distribution(self) -> tuple[np.ndarray, np.ndarray]:
        """
        The prior over the 1,820 keeps that stage 2 trains against, and the flush marginal.

        `keep_flush` is the bridge that lets a pegging model condition on a flush without the prior
        splitting into separate classes: one extra number per cell rather than a second axis
        (§8.2.1 needed the same signal for ceilings).
        """
        table = self.nodes
        keys = table.keep_index.astype(np.intp).ravel()
        flush = table.keep_flush.ravel()

        keep = np.zeros((NUM_KEEPS, 2), dtype=np.float64)
        flushed = np.zeros((NUM_KEEPS, 2), dtype=np.float64)
        for seat in Seat:
            slot = SLOT[seat]
            mass = (self.weights[slot] * self.node_weight[:, None]).ravel()
            keep[:, slot] = np.bincount(keys, weights=mass, minlength=NUM_KEEPS)
            flushed[:, slot] = np.bincount(keys, weights=mass * flush, minlength=NUM_KEEPS)

        # taken on the raw masses, before normalising, or the ratio comes out scaled
        occupied = keep > 0
        ratio = np.zeros_like(keep)
        ratio[occupied] = flushed[occupied] / keep[occupied]
        if ratio.min() < -1e-9 or ratio.max() > 1 + 1e-9:
            raise ValueError('P(flush) left [0, 1]; the two masses it is a ratio of disagree')

        keep /= keep.sum(axis=0, keepdims=True)
        return keep, ratio


if __name__ == '__main__':
    began = time.perf_counter()
    solved = DiscardSolver().solve()
    print(f'solved in {time.perf_counter() - began:.0f}s after {solved.iterations} iterations; '
          f'stale δ_discard = {solved.stale:.5f}')

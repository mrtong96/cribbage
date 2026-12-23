"""
Stage 1: the discard fixed point (DESIGN.md §5.2, §5.5).

Two changes of substance from version_2's `first_two_stages.py`:

  * **each seat reweights against the other seat's distribution.** v2 alternated passes but
    wrote both into one shared `discard_vector`, so the dealer was best-responding to a
    distribution that was half its own (§2.4.2).
  * **δ₁ is reported.** The exact oracle gap is free here — a discard best response *is* the
    max over the 15 options the pass already prices — and it is decomposed into the price of
    randomizing at the current temperature versus genuine non-convergence (§4.2).

The whole pass is chunked numpy; nothing iterates a node in python.
"""
from dataclasses import dataclass

import time

import numpy as np

from version_3.src.core import cards, pairs, tables
from version_3.src.core.seats import DEALER, NON_DEALER, SEAT_NAMES, SEATS  # noqa: F401
from version_3.src.stage1_discard import report
from version_3.src.stage1_discard.nodes import DiscardNodes, load_nodes

DEFAULT_CHUNK = 8192


@dataclass
class DiscardGap:
    """δ₁ for one seat, in points per hand (§4.2)."""
    total: float      # max_d EV − Σ_d π_d EV_d, weighted over nodes
    mixing: float     # the part explained by the softmax deliberately randomizing at τ
    stale: float      # the rest: genuine non-convergence

    def __str__(self) -> str:
        return f'δ₁={self.total:.5f} (mixing {self.mixing:.5f}, stale {self.stale:.5f})'


@dataclass
class Stage1Result:
    discard_weights: np.ndarray   # (2, N, 15) float32 — the policy, per seat
    discard_dist: np.ndarray      # (2, 169)   float64 — induced marginal over pair classes
    keep_dist: np.ndarray         # (1820, 2)  float64 — the §6.5 prior
    keep_discard_dist: np.ndarray  # (1820, 169, 2) float64 — the §9.4.2 blocker joint
    p_flush: np.ndarray           # (1820, 2)  float64 — the §9.4.3 bridge
    node_regret: np.ndarray       # (2, N)     float32 — δ₁ before weighting, per node
    gaps: dict[int, DiscardGap]
    iterations: int
    history: list[dict]


#: Downstream of `peg_ev`, so it belongs to a model rather than to the project (§7.1).
SOLUTION_NAME = 'stage1_solution.npz'
SOLUTION_CACHE = tables.model_dir() / SOLUTION_NAME

#: float slack for ratios that are exactly bounded in real arithmetic
PROBABILITY_TOLERANCE = 1e-9


def _validate_probability(values: np.ndarray, name: str) -> None:
    """Raise if `values` leaves [0, 1] by more than float noise."""
    low, high = float(values.min()), float(values.max())
    if low < -PROBABILITY_TOLERANCE or high > 1.0 + PROBABILITY_TOLERANCE:
        offenders = np.argwhere((values < -PROBABILITY_TOLERANCE) | (values > 1.0 + PROBABILITY_TOLERANCE))
        raise ValueError(
            f'{name} left [0, 1]: min={low!r} max={high!r} over {len(offenders)} cells; '
            f'first offenders {offenders[:5].tolist()}. This is a solver bug — the masses it '
            f'is a ratio of have gone out of agreement.'
        )


class DiscardSolver:
    """
    Logit fictitious play over the 169-class discard marginals.

    `peg_ev` is `float32[1820, 2]`; passing zeros reproduces version_2's problem (§4.1).
    """

    def __init__(self, nodes: DiscardNodes, chunk: int = DEFAULT_CHUNK, use_gemm: bool = True):
        self.nodes = nodes
        self.chunk = chunk
        self.use_gemm = use_gemm

        self.pair_counts = tables.pair_vector_counts().astype(np.float64)
        self.pair_counts_f32 = self.pair_counts.astype(np.float32)
        self.pair_counts_blocker = tables.pair_vector_counts().astype(pairs.BLOCKER_DTYPE)
        self.pair_matrix_counts = tables.card_pair_matrix_counts().astype(pairs.BLOCKER_DTYPE)
        self.crib_matrix = tables.crib_pair_score_matrix().astype(np.float32)
        # contiguous with the 169 axis last, so the §10.2 GEMM does not copy
        self.crib_matrix_t = np.ascontiguousarray(self.crib_matrix.T)

        self.total_weight = float(nodes.weight.sum())
        self.node_weight = nodes.weight.astype(np.float64) / self.total_weight

        uniform = np.full((len(nodes), tables.NUM_DISCARDS), 1.0 / tables.NUM_DISCARDS, dtype=np.float32)
        self.discard_weights = np.stack([uniform, uniform.copy()])
        # per-node regret, retained so §8.4 can ask *where* the gap lives rather than only
        # how big it is. It is the same quantity δ₁ sums, before the node weighting.
        self.node_regret = np.zeros((2, len(nodes)), dtype=np.float32)

    # ------------------------------------------------------------------ one pass

    def blockers(self, lo: int, hi: int) -> np.ndarray:
        """
        Opponent discard pairs still available to nodes [lo, hi).

        Depends only on the cards a node holds — not on the seat, the opponent distribution or
        `peg_ev` — so an iteration computes this once and both seats share it. It is the
        single most expensive thing in a stage-1 pass, so that sharing is worth the plumbing.
        """
        return pairs.build_blocker_counts_batch(
            self.pair_counts_blocker,
            self.pair_matrix_counts,
            self.nodes.rotated_cards[lo:hi],
            self.nodes.discard_pair_index[lo:hi],
        )

    def evaluate_chunk(self, lo: int, hi: int, seat: int, opponent_dist: np.ndarray,
                       peg_ev: np.ndarray, blockers: np.ndarray = None) -> np.ndarray:
        """EV of all 15 discards for nodes [lo, hi), against a frozen opponent."""
        nodes = self.nodes
        pair_index = nodes.discard_pair_index[lo:hi]
        if blockers is None:
            blockers = self.blockers(lo, hi)

        # The opponent's discards, renormalized for the cards we can see. float32 throughout:
        # these are 169 well-conditioned probabilities and the error stays at float32 epsilon,
        # far below anything that moves a discard decision. The softmax reduction below is a
        # different matter and stays in float64 (§10.3).
        reweighted = opponent_dist.astype(np.float32) * blockers / self.pair_counts_f32
        reweighted /= reweighted.sum(axis=1, keepdims=True)

        if self.use_gemm:
            # §10.2: compute all 169 classes as one dense GEMM and keep the 15 we want.
            # 11x the flops of a gather, but it is BLAS instead of a strided copy.
            all_classes = reweighted @ self.crib_matrix_t
            crib_ev = np.take_along_axis(all_classes, pair_index.astype(np.intp), axis=1)
        else:
            crib_ev = np.einsum('nk,ndk->nd', reweighted, self.crib_matrix[pair_index])

        sign = 1.0 if seat == DEALER else -1.0
        ev = nodes.keep_hand_ev[lo:hi] + sign * crib_ev
        ev = ev + sign * nodes.heels_ev[lo:hi, None]
        ev = ev + peg_ev[nodes.keep_combo_index[lo:hi], seat]
        return ev

    def evaluate_breakdown(self, lo: int, hi: int, seat: int, opponent_dist: np.ndarray,
                           peg_ev: np.ndarray) -> dict[str, np.ndarray]:
        """
        The same EV as `evaluate_chunk`, split into the four terms of §3.

        Serving and the trainer need the split — "keeping the flush was worth +0.6 in the hand
        but −0.9 in pegging" is the useful sentence, not the total (§12.2). Kept separate from
        `evaluate_chunk` so the hot path carries no branch for it; a test asserts they agree.
        """
        nodes = self.nodes
        pair_index = nodes.discard_pair_index[lo:hi]

        reweighted = (
            opponent_dist.astype(np.float32) * self.blockers(lo, hi) / self.pair_counts_f32
        )
        reweighted /= reweighted.sum(axis=1, keepdims=True)

        crib = np.take_along_axis(
            reweighted @ self.crib_matrix_t, pair_index.astype(np.intp), axis=1,
        )
        sign = 1.0 if seat == DEALER else -1.0
        heels = np.broadcast_to(nodes.heels_ev[lo:hi, None], crib.shape)

        terms = {
            'hand': nodes.keep_hand_ev[lo:hi],
            'crib': sign * crib,
            'heels': sign * heels,
            'peg': peg_ev[nodes.keep_combo_index[lo:hi], seat],
        }
        terms['total'] = sum(terms.values())
        return terms

    def solve_iteration(self, opponent_dists: np.ndarray, peg_ev: np.ndarray,
                        temperature: float) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        One logit best response for **both** seats.

        Both are done in a single sweep over the chunks so the blocker computation is shared
        (see `blockers`). They are independent within an iteration: each responds to a
        snapshot of the other's distribution, and neither reads the other's new weights.

        Args:
            opponent_dists: (2, 169) — `opponent_dists[s]` is what seat `s` responds to.
        """
        nodes = self.nodes
        num_nodes = len(nodes)

        new_weights = np.empty_like(self.discard_weights)
        induced = np.zeros((2, pairs.NUM_PAIR_CLASSES), dtype=np.float64)
        totals = {seat: [0.0, 0.0] for seat in SEATS}

        for lo in range(0, num_nodes, self.chunk):
            hi = min(lo + self.chunk, num_nodes)
            shared_blockers = self.blockers(lo, hi)
            node_w = self.node_weight[lo:hi]
            pair_index = nodes.discard_pair_index[lo:hi].ravel()

            for seat in SEATS:
                ev = self.evaluate_chunk(
                    lo, hi, seat, opponent_dists[seat], peg_ev, blockers=shared_blockers,
                )
                best = ev.max(axis=1)

                # δ₁ against the policy we are actually playing (§4.2)
                played = self.discard_weights[seat][lo:hi]
                regret = best - np.einsum('nd,nd->n', played, ev)
                self.node_regret[seat][lo:hi] = regret
                totals[seat][0] += float(node_w @ regret)

                # softmax; subtract the row max and reduce in float64 (§10.3)
                weights = np.exp((ev - best[:, None]).astype(np.float64) * temperature)
                weights /= weights.sum(axis=1, keepdims=True)

                # the part of the gap that is only the cost of randomizing at this temperature
                totals[seat][1] += float(node_w @ (best - np.einsum('nd,nd->n', weights, ev)))

                new_weights[seat][lo:hi] = weights
                induced[seat] += np.bincount(
                    pair_index,
                    weights=(weights * node_w[:, None]).ravel(),
                    minlength=pairs.NUM_PAIR_CLASSES,
                )

        induced /= induced.sum(axis=1, keepdims=True)
        gaps = {
            seat: DiscardGap(total=total, mixing=mixing, stale=total - mixing)
            for seat, (total, mixing) in totals.items()
        }
        report.check_invariants(gaps)
        return new_weights, induced, gaps

    # ------------------------------------------------------------------ the fixed point

    def solve(self, peg_ev: np.ndarray = None, iterations: int = 12, tol: float = 1e-4,
              temperature=lambda i: 1.0 + i, averaging: bool = True,
              verbose: bool = True, initial_dist: np.ndarray = None) -> Stage1Result:
        """
        Args:
            initial_dist: (2, 169) opponent marginals to start from. The outer loop passes the
                previous iteration's answer: `peg_ev` moves a little between iterations, so the
                fixed point moves a little too, and restarting from the blocker-free uniform
                would throw away a solve that is already almost right.
        """
        nodes = self.nodes
        if peg_ev is None:
            peg_ev = np.zeros((cards.NUM_RANK_COMBOS, 2), dtype=np.float32)

        if initial_dist is None:
            # the blocker-free marginal: every pair equally likely per card
            uniform = self.pair_counts / self.pair_counts.sum()
            dist = np.stack([uniform.copy(), uniform.copy()])
        else:
            dist = np.array(initial_dist, dtype=np.float64, copy=True)
        averaged = dist.copy()

        gaps: dict[int, DiscardGap] = {}
        history: list[dict] = []
        done = 0

        for iteration in range(iterations):
            tau = temperature(iteration)
            drift = 0.0

            # each seat responds to the *other* seat's distribution (§2.4.2)
            weights, induced, gaps = self.solve_iteration(averaged[::-1], peg_ev, tau)
            for seat in SEATS:
                self.discard_weights[seat] = weights[seat]
                drift = max(drift, float(np.abs(induced[seat] - dist[seat]).sum()))
                dist[seat] = induced[seat]

            if averaging:
                # fictitious play: respond to the running average, not the last iterate (§5.2)
                step = 1.0 / (iteration + 1)
                averaged += step * (dist - averaged)
            else:
                averaged = dist.copy()

            stale = max(gaps[s].stale for s in SEATS)
            history.append({
                'iteration': iteration, 'temperature': tau, 'drift': drift,
                'gap_total': sum(gaps[s].total for s in SEATS),
                'gap_stale': sum(gaps[s].stale for s in SEATS),
            })
            done = iteration + 1

            if verbose:
                print(f'  iter {iteration:2d}  τ={tau:5.2f}  drift={drift:.2e}  '
                      f'dealer {gaps[DEALER]}  non-dealer {gaps[NON_DEALER]}')

            # §4.3: stop on the stale part, not the total — the mixing part is the
            # temperature's doing and would never fall below any tolerance
            if stale < tol and drift < tol:
                break

        keep_dist, p_flush = self.keep_distribution()
        return Stage1Result(
            discard_weights=self.discard_weights,
            discard_dist=dist,
            keep_dist=keep_dist,
            keep_discard_dist=self.keep_discard_distribution(),
            p_flush=p_flush,
            node_regret=self.node_regret,
            gaps=gaps,
            iterations=done,
            history=history,
        )

    # ------------------------------------------------------------------ outputs

    def keep_distribution(self) -> tuple[np.ndarray, np.ndarray]:
        """
        The §6.5 prior over the 1820 pegging classes, and the §9.4.3 flush marginal.

        `p_flush` is the bridge that lets the learner condition on a flush signal without the
        prior splitting into separate classes: one extra float per cell.
        """
        nodes = self.nodes
        combo = nodes.keep_combo_index.astype(np.intp).ravel()

        keep_dist = np.zeros((cards.NUM_RANK_COMBOS, 2), dtype=np.float64)
        flush_mass = np.zeros((cards.NUM_RANK_COMBOS, 2), dtype=np.float64)

        for seat in SEATS:
            mass = (self.discard_weights[seat] * self.node_weight[:, None]).ravel()
            keep_dist[:, seat] = np.bincount(combo, weights=mass, minlength=cards.NUM_RANK_COMBOS)
            flush_mass[:, seat] = np.bincount(
                combo, weights=mass * nodes.flush_keep.ravel(), minlength=cards.NUM_RANK_COMBOS,
            )

        # the ratio has to be taken on the raw masses, before keep_dist is normalized, or it
        # comes out scaled by the normalizing constant
        occupied = keep_dist > 0
        p_flush = np.zeros_like(keep_dist)
        p_flush[occupied] = flush_mass[occupied] / keep_dist[occupied]

        # flush_mass is the same mass restricted to flush keeps, so this ratio is in [0, 1] by
        # construction. Outside that range means the masses disagree — a solver bug, not
        # something to clip away.
        _validate_probability(p_flush, 'p_flush')

        for seat in SEATS:
            keep_dist[:, seat] /= keep_dist[:, seat].sum()
        return keep_dist, p_flush

    def keep_discard_distribution(self) -> np.ndarray:
        """
        (1820, 169, 2): how often each (keep, discarded pair class) occurs together.

        §9.4.2's fix. Sampling a keep alone leaves the two discarded cards unmodelled, so four
        of the twelve cards on the table block nothing — a player who discarded an ace has
        genuinely removed it from the opponent's reach and the sampler had no way to know.

        The discard keeps its full 169-class identity rather than collapsing to a rank pair.
        Blocking itself only needs the ranks, but the suitedness is evidence about whether the
        opponent kept a flush (§9.4.3), and throwing it away here would make that signal harder
        to recover downstream for very little saving.
        """
        combo = self.nodes.keep_combo_index.astype(np.intp).ravel()
        pair = self.nodes.discard_pair_index.astype(np.intp).ravel()
        flat = combo * pairs.NUM_PAIR_CLASSES + pair
        size = cards.NUM_RANK_COMBOS * pairs.NUM_PAIR_CLASSES

        joint = np.zeros((cards.NUM_RANK_COMBOS, pairs.NUM_PAIR_CLASSES, 2), dtype=np.float64)
        for seat in SEATS:
            mass = (self.discard_weights[seat] * self.node_weight[:, None]).ravel()
            counts = np.bincount(flat, weights=mass, minlength=size)
            joint[:, :, seat] = counts.reshape(cards.NUM_RANK_COMBOS, pairs.NUM_PAIR_CLASSES)
            joint[:, :, seat] /= joint[:, :, seat].sum()
        return joint


def save_solution(result: Stage1Result, path=SOLUTION_CACHE) -> None:
    """Persist a solve so the bots (§11), the GUI (§12) and serving can load it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        discard_weights=result.discard_weights,
        discard_dist=result.discard_dist,
        keep_dist=result.keep_dist,
        keep_discard_dist=result.keep_discard_dist,
        p_flush=result.p_flush,
        node_regret=result.node_regret,
        iterations=np.array(result.iterations),
        gap_total=np.array([result.gaps[seat].total for seat in SEATS]),
        gap_stale=np.array([result.gaps[seat].stale for seat in SEATS]),
    )


def load_solution(path=SOLUTION_CACHE) -> dict:
    """The arrays `save_solution` wrote. Raises if the solve has not been run."""
    if not path.exists():
        raise FileNotFoundError(
            f'no solved stage-1 policy at {path}; run `python -m version_3.src.stage1_discard.solver`'
        )
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


if __name__ == '__main__':
    started = time.perf_counter()
    solved = DiscardSolver(load_nodes(verbose=False)).solve()
    save_solution(solved)
    print(f'solved in {time.perf_counter() - started:.0f}s -> {SOLUTION_CACHE}')

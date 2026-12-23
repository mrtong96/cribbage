"""
The shape of §6.2's gate: where a win-rate objective could pay, and how much (DESIGN.md §6.2, §8.1.3).

§6.2's gate is two sweeps and one number. Before paying for the second sweep it is worth knowing
the *shape* of what it would find — which states carry the opportunity, and how the win-rate
optimality gap behaves across the board. That is what this measures.

**`objective_gap` is the quantity the gate is about, and it is an optimality gap:**

    objective_gap(S)  =  W(the W-optimal throw)  -  W(the points-optimal throw)
    points_gap(S)     =  EV(the points-optimal throw) - EV(the W-optimal throw)

with **both** throws ranked from the *same* sampled tables. That is what makes it a gap rather than
a comparison: a win-rate optimiser can always fall back on the points choice, so it is `>= 0` by
construction, and it measures what a perfect win-rate model could add on top of a points model
built from identical information. `points_gap` is what that costs in points, and the ratio is the
exchange rate — how much win probability a sacrificed point buys.

**`versus_stage1` is not an optimality gap and must not be read as one.** It compares this model's
choice against stage 1's *exactly enumerated* points ranking, so it mixes the objective with the
fact that this estimator marginalises over opponent holdings where stage 1 conditions on the six
cards actually held (§8.1.2). It can be negative, and far from the target it is — the same fact the
ladder reports when the win-rate objective is left on everywhere (§8.1.3). Subtracting it from
`objective_gap` and calling the result a net gain is a category error: their difference is largely a
sampling bias shared between this module's `W` and its own points ranking, not a price paid for
anything.

**Both `W` and the outcome tables are the ones fitted on `solved+pegging`.** That is deliberate and
it is what makes the reading interpretable: the point is to isolate *how much a win-rate-aware model
could gain*, holding fixed the fact that the model underneath is not itself EV-optimal. Measuring
against a `W` derived from some better policy would confound the two.

**Choices are made on one sample and scored on another.** A gap is a maximum minus a particular
value, so scoring it on the same estimates that chose it would credit the optimizer for its own
sampling noise. Two independent `by_keep` runs are therefore used, and the difference between the
cross-fitted and naive readings is reported rather than assumed small.

**The `mu`-weighted total is a legitimate reading, and §6.2 needs one word of care here.** That
section warns that averaging per-state improvements against `mu` double-counts — and it does, *if
the second sweep has also been run*. The two are the same aggregation performed in opposite
directions: backward induction propagates a local improvement to the root, and the
performance-difference identity sums it forward,

    W(new) - W(old)  =  sum over states of  visits(S) * advantage(S)

Doing both and adding is the double count. Doing this one *instead* is a substitute for the sweep,
not an addition to it — and it is checked: against `pegging-aware` it predicts +0.0085 where the
ladder measured +0.0074 over 16,000 pairs. `expected_gain` performs it.

Two ways to get that wrong, both found by the number coming out too small:

  * **a pair is two games.** `(W - L) / N` is twice the win-rate edge `(W + S/2) / N - 1/2`, and
    quoting the first against a per-decision advantage overstates the gap by a factor of two;
  * **a uniform grid under-resolves the endgame.** At stride 4 the mean `epsilon` inside
    `rem <= 12` reads 0.0022 against a mass-weighted 0.0105, because `epsilon` swings from nothing
    to 0.10 over the last dozen points and the visited mass sits on the same states. Hence
    `BANDS`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from version_4.src.discard.nodes import THROWS, nodes
from version_4.src.discard.serving import canonical_view
from version_4.src.rules.cards import DECK
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat
from version_4.src.lattice.state import SCORES, SEAT_SLOTS

#: scores between sampled states, coarse far from the target and fine near it. `epsilon` is flat at
#: zero over most of the board and swings from nothing to 0.04 across the last dozen points, so a
#: uniform grid spends its budget where there is nothing to see and under-resolves the only region
#: that matters. Visited mass concentrates in the same place, which compounds the error: a stride-4
#: grid put the mean `epsilon` inside `rem <= 12` at 0.0022 while its mass-weighted value was
#: 0.0105.
BANDS = ((0, 60, 10), (60, 96, 6), (96, 110, 3), (110, SCORES, 1))

STRIDE = 4

ARTIFACT = 'gate_shape'


@dataclass(frozen=True, slots=True)
class Shape:
    """Per-state optimality gaps, `nan` where the grid did not land."""

    objective_gap: np.ndarray
    versus_stage1: np.ndarray
    points_gap: np.ndarray
    disagreement: np.ndarray
    naive_win_gap: np.ndarray
    deals: int
    stride: int
    seconds: float
    build: str = field(default_factory=lambda: '')

    @property
    def measured(self) -> np.ndarray:
        return np.isfinite(self.objective_gap)

    @property
    def epsilon(self) -> np.ndarray:
        """The optimality gap, named for what §6.2 calls it. Non-negative by construction."""
        return self.objective_gap

    def at(self, hero: int, villain: int, seat: Seat) -> float:
        return float(self.objective_gap[hero, villain, SEAT_SLOTS.index(seat)])

    @property
    def optimizer_bias(self) -> float:
        """
        How much the naive reading overstates the gap by scoring choices on their own sample.

        Reported rather than assumed: if this were a large share of the gap, the shape is mostly
        noise and the whole measurement is worthless.
        """
        seen = self.measured
        return float(np.mean(self.naive_win_gap[seen] - self.versus_stage1[seen]))

    def __repr__(self) -> str:
        seen = self.measured
        return (f'<gate shape: {int(seen.sum()):,} states x {self.deals} deals, stride '
                f'{self.stride}; epsilon mean {np.mean(self.objective_gap[seen]):.4f} max '
                f'{np.max(self.objective_gap[seen]):.4f}, min {np.min(self.objective_gap[seen]):+.6f}; '
                f'optimizer bias {self.optimizer_bias:+.5f}; {self.seconds:.0f}s>')


def graded_scores(bands=BANDS) -> list[int]:
    """The scores to visit: sparse early, tightening to every point over the last eleven."""
    out: list[int] = []
    for start, stop, step in bands:
        out.extend(range(start, min(stop, SCORES), step))
    return sorted(set(out))


def nearest(scores: list[int]) -> np.ndarray:
    """`nearest[s]` — the sampled score standing in for `s`, for aggregating over the full board."""
    grid = np.asarray(scores)
    return grid[np.abs(np.arange(SCORES)[:, None] - grid[None, :]).argmin(axis=1)]


def expected_gain(shape: 'Shape', mass: np.ndarray, hands: float,
                  within: int | None = None) -> float:
    """
    What the per-state gaps predict a game is worth, by the performance-difference identity:

        W(new) - W(old)  =  sum over states of  visits(S) * advantage(S)

    Every live state is charged the `epsilon` of the nearest sampled one, so the whole of `mass` is
    used rather than the sampled fraction renormalised — which would assume the states the grid
    skipped resemble the ones it kept, and near the target they do not.

    Args:
        mass: `mu(S)`, the share of hand boundaries at each state (§8.5).
        hands: decisions per game, which is what turns a per-decision advantage into a game one.
        within: charge only states this close to the target, matching a policy that switches the
            objective on there and plays the baseline elsewhere.
    """
    scores = sorted({int(s) for s in np.argwhere(np.isfinite(shape.epsilon))[:, 0]})
    stand_in = nearest(scores)
    charged = shape.epsilon[stand_in[:, None], stand_in[None, :], :]

    if within is not None:
        hero, villain, _ = np.meshgrid(np.arange(SCORES), np.arange(SCORES),
                                       np.arange(len(SEAT_SLOTS)), indexing='ij')
        charged = np.where(TARGET - np.maximum(hero, villain) <= within, charged, 0.0)
    return float(hands * np.nansum(mass * charged))


def sample_deals(count: int, seed: int = 0):
    """
    Six-card deals, each with the node data the pricing needs, prepared once.

    The *same* deals are used at every state, which makes the comparison across states paired: a
    difference between two states is then a difference in the objective rather than in the cards.
    """
    rng = np.random.default_rng(seed)
    table = nodes()
    out = []
    for _ in range(count):
        six = tuple(sorted((DECK[i] for i in rng.choice(len(DECK), 6, replace=False)),
                           key=DECK.index))
        node, ordered = canonical_view(six)
        out.append((six, ordered,
                    table.keep_index[node].astype(np.int64),
                    table.throw_class[node].astype(np.int64)))
    return out


def points_values(deals, points, seat: Seat) -> list[np.ndarray]:
    """
    Each deal's fifteen throws in points, in canonical throw order.

    Score-independent by construction — that is what stage 1's objective *is* — so this is computed
    once per seat and reused at every state, which is most of why the sweep below is affordable.
    """
    out = []
    for six, ordered, _keeps, _throws in deals:
        priced = points.values(seat, six)
        out.append(np.array([priced[frozenset((ordered[a], ordered[b]))] for a, b in THROWS]))
    return out


def measure(deals, points, choose, score, stride: int = STRIDE, lo: int = 0,
            scores: list[int] | None = None, target: int = TARGET,
            verbose: bool = True) -> Shape:
    """
    Walk a grid of states and record both gaps at each.

    Args:
        choose: the `Pricer` whose values pick the win-rate throw.
        score: an independent `Pricer` used only to *evaluate* the choice, so the gap is not
            credited with the noise that produced it. Pass `choose` again to see the naive figure.
        scores: the scores to visit, defaulting to `graded_scores()`. `stride` and `lo` build a
            uniform grid instead, which is what the graded one replaced.
    """
    shape = (SCORES, SCORES, len(SEAT_SLOTS))
    objective_gap = np.full(shape, np.nan)
    versus_stage1 = np.full(shape, np.nan)
    points_gap = np.full(shape, np.nan)
    disagreement = np.full(shape, np.nan)
    naive = np.full(shape, np.nan)

    by_seat = {seat: points_values(deals, points, seat) for seat in Seat}
    started = time.perf_counter()
    grid = graded_scores() if scores is None else sorted(scores)

    for hero in grid:
        for villain in grid:
            for slot, seat in enumerate(SEAT_SLOTS):
                lost_win, lost_points, differ, lost_naive, used = 0.0, 0.0, 0, 0.0, 0
                lost_objective = 0.0
                for index, (_six, _ordered, keeps, throws) in enumerate(deals):
                    picked, usable = choose.values(seat, keeps, throws, hero, villain)
                    if not usable.all():
                        continue
                    judged, ok = score.values(seat, keeps, throws, hero, villain)
                    if not ok.all():
                        continue
                    used += 1
                    ev = by_seat[seat][index]
                    best_win = int(np.argmax(picked))
                    best_ev = int(np.argmax(ev))
                    # the same candidates ranked on points by the *same* tables, which is the
                    # control that separates the objective from the estimator
                    same = int(np.argmax(choose.points(seat, keeps, throws)))
                    lost_objective += judged[best_win] - judged[same]
                    lost_win += judged[best_win] - judged[best_ev]
                    lost_naive += picked[best_win] - picked[best_ev]
                    lost_points += ev[best_ev] - ev[best_win]
                    differ += best_win != best_ev
                if used:
                    objective_gap[hero, villain, slot] = lost_objective / used
                    versus_stage1[hero, villain, slot] = lost_win / used
                    naive[hero, villain, slot] = lost_naive / used
                    points_gap[hero, villain, slot] = lost_points / used
                    disagreement[hero, villain, slot] = differ / used
        if verbose:
            print(f'  hero {hero:3d}/{SCORES - 1}  {time.perf_counter() - started:5.0f}s',
                  flush=True)

    return Shape(objective_gap=objective_gap, versus_stage1=versus_stage1, points_gap=points_gap,
                 disagreement=disagreement,
                 naive_win_gap=naive, deals=len(deals), stride=stride,
                 seconds=time.perf_counter() - started)


def save(shape: Shape, path) -> None:
    np.savez_compressed(path, objective_gap=shape.objective_gap,
                        versus_stage1=shape.versus_stage1, points_gap=shape.points_gap,
                        disagreement=shape.disagreement, naive_win_gap=shape.naive_win_gap,
                        deals=shape.deals, stride=shape.stride, seconds=shape.seconds)


def load(path) -> Shape:
    with np.load(path, allow_pickle=False) as data:
        return Shape(objective_gap=data['objective_gap'],
                     versus_stage1=data['versus_stage1'], points_gap=data['points_gap'],
                     disagreement=data['disagreement'], naive_win_gap=data['naive_win_gap'],
                     deals=int(data['deals']), stride=int(data['stride']),
                     seconds=float(data['seconds']))

"""
Warm-starting a solve at one score from a solve at another (DESIGN.md §18.6 W1, W2).

§18.6 walks the lattice in descending `s_h + s_v` and wants each solve to start from a neighbour's
regrets rather than from zero — §14.1 measured that as worth at least 5x. Two things have to be
settled before a sweep can rely on it, and neither is a tuning detail:

* **W1: how many rounds a warm link needs** to reach I6's tolerance, against a cold solve's budget;
* **W2: which neighbour to start from, and when to refuse.** A warm start can land on a *worse*
  equilibrium rather than merely take longer, because a CFR average strategy **is** its accumulated
  strategy sums, and sums accumulated against the old leaves are a bias. Bias does not anneal away
  with more iterations the way a bad initial iterate does.

**The head is score-free, so there is nothing to chain along until the leaves carry `W`.** Building
that for real is W3 to W6. This module supplies the surrogate those two measurements need, and it is
a surrogate in one respect only: where the true leaf splits its points between the seats exactly,
this splits the *tail's* differential by sign.

    leaf value to the pone  =  W(s_pone + a, s_dealer + b, the seat the pone takes next)

    a = a_head + max(d_tail, 0)      b = b_head + max(-d_tail, 0)

`a_head` and `b_head` are **exact**: the head's node key determines the points each seat has taken to
reach it, measured over the real tree as 54,305 path arrivals over 42,545 nodes with **zero** nodes
reachable at two different accumulations. Only `d_tail` — one scalar out of the frozen table — has to
be split, and plies 5-8 end on a last-card point, so its points mostly do fall to one side.

**What makes the donor rule affordable is that the weight histogram is score-free.** A leaf's value
depends on the score only through `(a, b)`, so the distribution of `(a, b)` over the tree is built
**once** and every donor distance afterwards is a dot product over a small grid:

    distance(S, S')  =  Σ  w[a, b] · |G_S[a, b] - G_S'[a, b]|

That matters because W8 has to rank donors for every one of 14,641 games, and it is also the same
currency §14.1's warm-start experiment was already denominated in, where "a one percent leaf shift
stood in for a one-point move".

**Both-cross is resolved to the pone.** When `a` and `b` would each carry a seat past the target the
hand really stopped at whichever award came first, and the surrogate cannot know. The pone shows
before the dealer (§3.4), so the pone is the better guess; §18.7's leaf factorisation is where the
ordering becomes exact.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from version_4.src.lattice.state import SCORES, SEAT_SLOTS
from version_4.src.pegging import head
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat

#: the pone of this hand deals the next one, so this is the slot its `W` is quoted in
NEXT = SEAT_SLOTS.index(Seat.DEALER)

#: points a single seat can take in one hand, as far as the grid goes. Clipped rather than sized
#: from the data so the grid is a fixed shape across states, which is what makes `weights` reusable.
CAP = 64


def accumulated(nodes, root: int) -> np.ndarray:
    """
    `(nodes, 2)` — the points each seat has taken on the way to each node.

    Raises if any node is reachable at two different accumulations. It is not, and that is the
    measured fact this module rests on: the node key already determines the running score, so
    carrying it refines the tree not at all. Asserting it here means a change upstream that broke it
    would stop the sweep rather than quietly value a leaf at the wrong board.
    """
    out = np.full((len(nodes), 2), -1, np.int64)
    stack = [(root, 0, 0)]
    while stack:
        index, pone, dealer = stack.pop()
        held = out[index]
        if held[0] >= 0:
            if held[0] != pone or held[1] != dealer:
                raise ValueError(
                    f'node {index} is reachable at ({pone}, {dealer}) and at '
                    f'({held[0]}, {held[1]}), so its key no longer determines the running score')
            continue
        out[index] = (pone, dealer)
        node = nodes[index]
        if node.leaf is not None:
            continue
        for slot, _rank in enumerate(node.acts):
            scored = node.points[slot]
            if node.turn == head.PONE:
                stack.append((node.kids[slot], pone + scored, dealer))
            else:
                stack.append((node.kids[slot], pone, dealer + scored))
        if node.pass_to >= 0:
            stack.append((node.pass_to, pone, dealer))
        if node.reset_to >= 0:
            take = int(node.award != 0.0)
            if node.last == head.PONE:
                stack.append((node.reset_to, pone + take, dealer))
            elif node.last >= 0:
                stack.append((node.reset_to, pone, dealer + take))
            else:
                stack.append((node.reset_to, pone, dealer))
    return out


def pairs(nodes, accum: np.ndarray, blocks: dict) -> dict:
    """
    `{leaf node -> (a, b)}` as integer arrays, the point pair each leaf cell would leave.

    The head half is exact and the tail's differential is split by sign — see the module note. Held
    per **node** rather than per block because two leaves sharing a tail block have taken different
    routes to it, which is the whole reason the accumulation had to be carried.
    """
    out = {}
    for index, node in enumerate(nodes):
        if node.leaf is None:
            continue
        got = blocks.get(node.leaf)
        rows, cols = node.shape
        if got is None:
            differential = np.zeros((rows, cols))
        else:
            differential = np.asarray(got)[:rows, :cols]
        rounded = np.rint(differential).astype(np.int64)
        a = np.clip(accum[index, 0] + np.maximum(rounded, 0), 0, CAP)
        b = np.clip(accum[index, 1] + np.maximum(-rounded, 0), 0, CAP)
        out[index] = (a, b)
    return out


def weights(nodes, leaf_pairs: dict) -> np.ndarray:
    """
    `(CAP + 1, CAP + 1)` — where a hand's points land, chance-weighted and **score-free**.

    Built once and reused for every donor distance. Weighted by the deal alone rather than by reach
    under some strategy: a distance used to *rank* donors wants the shape of the outcome space, and
    a reach weighting would tie the ranking to whichever policy happened to produce it.
    """
    flat = np.zeros((CAP + 1) * (CAP + 1))
    for index, (a, b) in leaf_pairs.items():
        chance = np.asarray(nodes[index].chance, dtype=np.float64)
        rows, cols = nodes[index].shape
        flat += np.bincount((a * (CAP + 1) + b).ravel(),
                            weights=chance[:rows, :cols].ravel(),
                            minlength=flat.size)
    total = flat.sum()
    return (flat / total if total > 0 else flat).reshape(CAP + 1, CAP + 1)


def grid(win: np.ndarray, pone: int, dealer: int, target: int = TARGET) -> np.ndarray:
    """
    `(CAP + 1, CAP + 1)` — `W` to the pone for every point pair a hand could leave.

    This is the whole score dependence of the solve, in a 4,225-cell table. Everything expensive
    downstream is a lookup into it.
    """
    a = np.arange(CAP + 1)[:, None]
    b = np.arange(CAP + 1)[None, :]
    after_pone = np.minimum(pone + a, SCORES - 1)
    after_dealer = np.minimum(dealer + b, SCORES - 1)
    out = win[after_pone, after_dealer, NEXT]
    # the pone shows first, so a pone crossing is checked first; see the module note
    out = np.where(pone + a >= target, 1.0, out)
    return np.where((pone + a < target) & (dealer + b >= target), 0.0, out)


def distance(w: np.ndarray, win: np.ndarray, source: tuple[int, int],
             target: tuple[int, int]) -> float:
    """
    How far apart two scores are **in the values a solve would see**, not in points.

    Score distance is the wrong metric and cheaply misleading: a step along an anti-diagonal moves
    the difference by two, and near the target a single point can flip a whole region of the grid to
    a certainty while far from it a dozen points barely move `W` at all.
    """
    return float((w * np.abs(grid(win, *source) - grid(win, *target))).sum())


def donors(pone: int, dealer: int, solved) -> list[tuple[int, int]]:
    """
    Every already-solved score a target could start from, nearest-in-total first.

    Three families, and they are not equally close (§18.6 W2): the chain's own predecessor along the
    anti-diagonal moves the difference by **two**; the diagonal above moves it by one and is solved
    because its total is larger; the same score with the seats swapped is on the same diagonal, so
    it is independent and available.
    """
    candidates = [(pone + 1, dealer), (pone, dealer + 1),          # the diagonal above
                  (pone + 1, dealer - 1), (pone - 1, dealer + 1),  # along this one
                  (dealer, pone)]                                  # seats swapped
    seen, out = set(), []
    for spot in candidates:
        if spot in seen or spot == (pone, dealer):
            continue
        seen.add(spot)
        if 0 <= spot[0] < SCORES and 0 <= spot[1] < SCORES and spot in solved:
            out.append(spot)
    return out


def choose(pone: int, dealer: int, solved, w: np.ndarray, win: np.ndarray,
           theta: float) -> tuple[tuple[int, int] | None, float]:
    """
    `(donor, distance)`, or `(None, distance)` when the nearest is still too far to start from.

    `theta` is W2's crossover and is **measured, not assumed** — `crossover()` is what fixes it.
    """
    best, gap = None, float('inf')
    for spot in donors(pone, dealer, solved):
        got = distance(w, win, (pone, dealer), spot)
        if got < gap:
            best, gap = spot, got
    if best is None:
        return None, float('inf')
    return (best if gap <= theta else None), gap


# --------------------------------------------------------------------------- the solve

def revalue(flat, nodes, leaf_pairs: dict, table: np.ndarray) -> None:
    """
    Point the tree's leaves at one score's `W`, and stop the tree adding points on the way.

    **Both halves matter.** Under a differential objective a node's action carries its own points
    and they sum along the path; under `W` the leaf value already accounts for every point taken to
    reach it, so leaving `pts` and `award` in place would count them twice — once in the leaf's
    `(a, b)` and once again as an increment.
    """
    for index, (a, b) in leaf_pairs.items():
        lo, hi = flat.voff[index], flat.voff[index + 1]
        flat.value[lo:hi] = table[a, b].ravel()
    flat.pts[:] = 0.0
    flat.award[:] = 0.0


@dataclass
class Link:
    """One score solved, and what it cost to solve it that way."""

    score: tuple[int, int]
    arm: str
    donor: tuple[int, int] | None
    gap: float                      # leaf distance from the donor, `inf` when cold
    iterations: int
    exploitability: float
    value: float
    seconds: float

    def __str__(self) -> str:
        via = 'cold' if self.donor is None else f'{self.donor} at {self.gap:.4f}'
        return (f'{self.score} {self.arm:>7s} via {via:>22s}: '
                f'exploitability {self.exploitability:.4f}  W {self.value:.4f}  '
                f'({self.seconds:.0f}s)')


@dataclass
class Run:
    """A chain of links, and the arms it was compared against."""

    links: list = field(default_factory=list)

    def by_arm(self) -> dict:
        out: dict = {}
        for link in self.links:
            out.setdefault(link.arm, []).append(link)
        return out


def curve(flat, nodes, checkpoints, arm: str = 'cold', keep=None) -> list:
    """
    `[(iterations, exploitability, value)]` for one arm, measured as the solve runs.

    Three arms, and the middle one is the whole point (§18.6 W2):

    * `cold` — regrets and strategy sums both zeroed, the reference;
    * `regrets` — the donor's regrets kept, its **strategy sums discarded**. Keeps the part of a warm
      start that is a better starting iterate and throws away the part that is a stale average;
    * `both` — everything kept, which is what a naive chain does.

    If `regrets` matches `both` the bias is not biting and the crossover can be loose; if it matches
    `cold` then only half the lever was ever real. Measuring exploitability rather than iteration
    count is what makes the distinction visible at all — a biased average converges just as fast, to
    somewhere worse.
    """
    import time

    from version_4.src.pegging import head_kernel

    if arm == 'cold' or keep is None:
        flat.regret[:] = 0.0
        flat.total[:] = 0.0
    else:
        flat.regret[:] = keep[0]
        flat.total[:] = keep[1] if arm == 'both' else 0.0

    out, done, started = [], 0, time.perf_counter()
    for mark in checkpoints:
        while done < mark:
            head_kernel.run(flat, learn=True)
            done += 1
        average = head_kernel.average(flat, nodes)
        gain_pone, gain_dealer, live = head_kernel.exploitability(flat, average)
        out.append((done, gain_pone + gain_dealer, live, time.perf_counter() - started))
    return out


def state(flat) -> tuple:
    """A copy of the CFR state, which is what a donor hands its successor."""
    return flat.regret.copy(), flat.total.copy()


def reached(rows, level: float) -> int | None:
    """The first checkpoint at or under `level`, or `None` if the run never got there."""
    for done, gap, _live, _secs in rows:
        if gap <= level:
            return done
    return None

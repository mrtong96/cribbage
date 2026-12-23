"""
The hand-level transition kernel (DESIGN.md §7.1.1, §7.3.2).

`K(S)` is a **joint histogram over `(Δ_pone, Δ_dealer)`** — how many points each player scored in
one hand, and how often. §8's whole sweep is a weighted sum against it:

    W(S) = Σ over outcomes  K(S)[Δ_h, Δ_v] · W(s_h + Δ_h, s_v + Δ_v, other(seat))

so the endgame solver never learns how `K` was produced, which is what lets §7.2 forbid it from
importing a policy at all.

The package is `score_histogram/` rather than `kernel/`: `pegging/kernel.py` already owns that word
for the compiled play routine, and two unrelated things called the kernel is a confusion this
project does not need.

**Exact on its support, not a discretization.** Cribbage scores are small non-negative integers, so
the bins *are* the outcomes. Every other domain that reaches for a histogram trades resolution for
size; here there is **no binning error whatever**, and the only error is sampling error (§7.1.3).
That is the main argument for the abstraction and worth not losing sight of.

**The joint is required. Marginals are not enough.** `Δ_pone` and `Δ_dealer` are strongly and
negatively dependent within a hand — pegging is a differential, so a point to one is often a point
denied the other, and the crib goes to exactly one player. Two marginals would halve the storage,
look entirely reasonable, and **change the answer**. §7.1.1 names this the single easiest way to
get `K` wrong, so `correlation` exists to be asserted on rather than merely reported, and
`independent_copy` exists only so a test can measure what the mistake would cost.

**Sparse, because the support is.** The dense grid is bounded by what one hand can produce
(§8.2.1's ceilings) and most of it never occurs. Stored as three parallel arrays so §8's inner loop
is one vectorized weighted sum.

**What is deliberately absent.** A histogram records how much each player scored, never *when* —
and near the target when decides the game, because a pone who pegs out wins before the dealer
counts (§3.4). That is §7.1.2's failure, it is the same statement as §5.4's, and the expansion that
repairs it inside the histogram boundary belongs to §8.3.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from version_4.src.rules.build import rules_build

#: probabilities are sums of floats rather than exact rationals, and are checked to this
TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class Origin:
    """
    Where a histogram came from: the generating policy, the sample count, the seed, the rules build.

    §7.3.2 requires all of it, because without the policy and the count "a stale kernel is
    structurally identical to a fresh one" — same shape, same invariants, silently describing a
    strategy that no longer exists. The rules build travels too: §3.7's drift makes figures
    *incomparable* rather than merely dated, so it belongs in the result and not in a README.

    §7.2's stronger claim is that this is **part of the data rather than metadata**, which is why
    it is a required field of the histogram and not an optional annotation beside it.
    """

    policy: str
    samples: int
    seed: int
    build: str = field(default_factory=rules_build)

    def __repr__(self) -> str:
        return f'<{self.policy} x{self.samples:,} seed={self.seed} build={self.build[:8]}>'


@dataclass(frozen=True, slots=True)
class ScoreHistogram:
    """
    A sparse joint distribution over one hand's outcome — the `K` of §7.1.1.

    `pone[i]`, `dealer[i]` and `probability[i]` describe one reachable outcome. Nothing is dense:
    the arrays hold only outcomes that occurred.
    """

    pone: np.ndarray
    dealer: np.ndarray
    probability: np.ndarray
    origin: Origin

    def __post_init__(self) -> None:
        if not (len(self.pone) == len(self.dealer) == len(self.probability)):
            raise ValueError('the three arrays describe one outcome each and must align')
        if len(self.probability) and float(self.probability.min()) < -TOLERANCE:
            raise ValueError('a probability went negative')
        total = float(self.probability.sum())
        if abs(total - 1.0) > TOLERANCE:
            raise ValueError(f'probabilities sum to {total!r}, not 1')

    # --- shape --------------------------------------------------------------------------------

    @property
    def support(self) -> int:
        """Outcomes that actually occur — what §4.4's swing is a spread over."""
        return len(self.probability)

    @property
    def span(self) -> tuple[int, int]:
        """The largest `(Δ_pone, Δ_dealer)` seen, to be read against §8.2.1's ceilings."""
        if not self.support:
            return (0, 0)
        return int(self.pone.max()), int(self.dealer.max())

    @property
    def density(self) -> float:
        """Occupied share of the dense grid its span implies — the case for storing it sparse."""
        high_pone, high_dealer = self.span
        cells = (high_pone + 1) * (high_dealer + 1)
        return self.support / cells if cells else 0.0

    # --- what it says --------------------------------------------------------------------------

    @property
    def means(self) -> tuple[float, float]:
        return (float(self.probability @ self.pone), float(self.probability @ self.dealer))

    @property
    def correlation(self) -> float:
        """
        Correlation between the two seats' gains — the reason this is a joint at all.

        Negative: a hand is largely a fixed quantity of points being divided between two players.
        A histogram reporting something near zero has lost the dependence, which is precisely what
        storing two marginals would do.
        """
        mean_pone, mean_dealer = self.means
        pone = self.pone - mean_pone
        dealer = self.dealer - mean_dealer
        covariance = float(self.probability @ (pone * dealer))
        spread = np.sqrt(float(self.probability @ pone ** 2)
                         * float(self.probability @ dealer ** 2))
        return covariance / spread if spread else 0.0

    def marginal(self, pone: bool = True) -> dict[int, float]:
        """One seat's distribution, with the dependence integrated away."""
        out: dict[int, float] = {}
        source = self.pone if pone else self.dealer
        for value, weight in zip(source.tolist(), self.probability.tolist()):
            out[value] = out.get(value, 0.0) + weight
        return out

    def dense(self) -> np.ndarray:
        """The full grid. For tests and inspection; the sweep never builds one."""
        high_pone, high_dealer = self.span
        grid = np.zeros((high_pone + 1, high_dealer + 1))
        grid[self.pone, self.dealer] = self.probability
        return grid

    def probability_of(self, pone: int, dealer: int) -> float:
        hit = (self.pone == pone) & (self.dealer == dealer)
        return float(self.probability[hit].sum())

    def __repr__(self) -> str:
        return (f'<K {self.support} outcomes, span {self.span}, '
                f'means {self.means[0]:.2f}/{self.means[1]:.2f}, '
                f'corr {self.correlation:+.3f}, {self.origin!r}>')


def from_counts(counts: Counter, origin: Origin) -> ScoreHistogram:
    """Build a histogram from `{(Δ_pone, Δ_dealer): occurrences}`."""
    if not counts:
        raise ValueError('a histogram needs at least one observed outcome')
    outcomes = sorted(counts)
    total = sum(counts.values())
    return ScoreHistogram(
        pone=np.array([pone for pone, _ in outcomes], dtype=np.int64),
        dealer=np.array([dealer for _, dealer in outcomes], dtype=np.int64),
        probability=np.array([counts[key] / total for key in outcomes], dtype=np.float64),
        origin=origin,
    )


def independent_copy(histogram: ScoreHistogram) -> ScoreHistogram:
    """
    The same two marginals, forced independent — **a wrong histogram, deliberately**.

    §7.1.1 calls storing marginals the single easiest way to get `K` wrong, and what makes it
    dangerous is that it fails quietly: the result is a valid distribution with the same support
    shape and *exactly* the same means. Only the dependence is gone. This exists so a test can
    measure what that costs rather than merely asserting it would be bad.
    """
    pone = histogram.marginal(True)
    dealer = histogram.marginal(False)
    scale = 10 ** 12
    counts: Counter = Counter()
    for first, left in pone.items():
        for second, right in dealer.items():
            weight = int(round(left * right * scale))
            if weight:
                counts[(first, second)] = weight
    return from_counts(counts, histogram.origin)


def expected(histogram: ScoreHistogram, table: np.ndarray) -> float:
    """
    `Σ K[Δ_h, Δ_v] · table[Δ_h, Δ_v]` — §8's inner loop, in one line.

    The sweep is this and nothing more, which is what keeps the endgame solver free of any
    dependence on how `K` was produced (§7.2).
    """
    return float(histogram.probability @ table[histogram.pone, histogram.dealer])

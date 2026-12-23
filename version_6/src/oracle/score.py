"""
The oracle: real deals, played through the rules, counted (DESIGN.md §7.1).

**Its only job is to be believed.** Everything else in this project is a model of the game; this
plays the game and reports what happened. version_4's references were themselves unvalidated, so
most of its debugging compared one derived number against another and the disagreement never said
which side to fix. An oracle is the one node in that graph with an independent warrant.

**It is allowed to be slow.** It runs against samples, not inside a loop, so nothing here is
compiled and nothing is clever. Where a choice exists between fast and obvious, this takes obvious.

**It reports an interval, never a point.** A sampled reference that quotes a bare mean invites a
comparison the sample cannot support, which is how a difference inside the noise becomes a bug
report. `Observed.interval` is the honest form and `rate` alone is not.
"""
import math
import random
from dataclasses import dataclass

from version_6.src.oracle import exact
from version_6.src.rules.size import Size


def deals(size: Size, n: int, seed: int = 0):
    """
    `n` real deals as `(pone, dealer, starter)`, from a stream a caller can reproduce.

    Its own `random.Random` rather than the kernels' generator: the oracle must not share an
    entropy source with the thing it is checking, or a defect in the dealer hides from the one
    component whose job is to find it.
    """
    rng = random.Random(seed)
    for _ in range(n):
        cards = rng.sample(range(size.deck), 2 * size.dealt + 1)
        yield (tuple(cards[:size.dealt]), tuple(cards[size.dealt:2 * size.dealt]), cards[-1])


def wilson(hits: int, n: int, level: float = 0.95) -> tuple:
    """
    A Wilson interval, which stays inside `[0, 1]` where the normal approximation does not.

    The normal interval goes negative at a low rate and past one at a high one, and the rates this
    project measures -- a flush, a crossing, a go -- are mostly near an end rather than the middle.
    """
    if n == 0:
        return (0.0, 1.0)
    z = 1.959963984540054 if level == 0.95 else math.sqrt(2) * _inverse_erf(level)
    rate = hits / n
    middle = rate + z * z / (2 * n)
    spread = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return ((middle - spread) / scale, (middle + spread) / scale)


def _inverse_erf(level: float) -> float:
    """Enough of the inverse error function for a confidence level, by bisection."""
    low, high = 0.0, 6.0
    for _ in range(80):
        mid = (low + high) / 2
        if math.erf(mid) < level:
            low = mid
        else:
            high = mid
    return (low + high) / 2


@dataclass(frozen=True, slots=True)
class Observed:
    """What a sample saw, and how uncertain it is. Never a bare mean."""

    hits: int
    n: int
    points: float

    @property
    def rate(self) -> float:
        """The observed proportion. Read `interval` beside it or do not read it at all."""
        return self.hits / self.n if self.n else 0.0

    @property
    def interval(self) -> tuple:
        """The Wilson interval around `rate`."""
        return wilson(self.hits, self.n)

    @property
    def mean_points(self) -> float:
        """Points per deal."""
        return self.points / self.n if self.n else 0.0

    def agrees_with(self, want: float) -> bool:
        """Whether `want` sits inside the interval. The only honest form of 'these match'."""
        low, high = self.interval
        return low <= want <= high

    def __repr__(self) -> str:
        low, high = self.interval
        return f'<Observed {self.rate:.5f} [{low:.5f}, {high:.5f}] over {self.n:,}>'


def observe(size: Size, n: int, measure, seed: int = 0) -> Observed:
    """
    Play `n` real deals and count what `measure` says about each.

    `measure(pone, dealer, starter)` returns `(hit, points)` -- a bool and a number -- so one walk
    serves a rate and a mean rather than needing two.
    """
    hits, points = 0, 0.0
    for pone, dealer, starter in deals(size, n, seed):
        got, worth = measure(pone, dealer, starter)
        hits += bool(got)
        points += worth
    return Observed(hits, n, points)


def decides_in_one_hand(size: Size, board) -> bool:
    """
    Whether one hand could carry either seat from `board` to the target.

    Uses `exact.most_in_one_hand`, which is a structural bound rather than a largest observed hand:
    a board called safe because nobody happened to sample the line that breaks it is the failure
    this exists to avoid.
    """
    room = exact.most_in_one_hand(size)
    return any(score + room >= size.target for score in board)


@dataclass(frozen=True, slots=True)
class Budget:
    """
    How far a term is from the truth, as a **reach-weighted RMS** with its own interval.

    §7.3's rule that an oracle reports an interval, applied to an approximation's error rather
    than to a value. The question a budget answers is not "is this term right" -- §4.3e and §4.3f
    say it is not, and by how much -- but "has it got worse", which is a question about a number
    and not about an ordering.

    **Reach-weighted, which the sampling does rather than the arithmetic.** An error at a state
    nobody reaches costs nothing, so each term should count in proportion to how often the game
    arrives there. Drawing the sample from the game's own deal distribution makes a plain mean
    over the sample exactly that weighting, with no weights to get wrong: hands the deck produces
    often appear often. A worst-case bound over states would be a different and much looser claim.

    **RMS and not the mean error**, because the two say different things. A term that is half a
    point high on one hand and half a point low on the next has a mean error of zero and is not
    accurate; squaring refuses to let errors cancel across states the model treats separately.

    **The sampled truth's own noise is subtracted** (`noise`). Comparing an estimate against a
    sampled reference measures both, and at `STANDARD` the reference's standard error is larger
    than the term being measured -- so a raw RMS here would mostly report how many draws were
    taken. `E[(estimate - sampled truth)^2] = (true error)^2 + Var(truth)/draws`, so subtracting
    the measured second piece leaves an unbiased estimate of the first. It is unbiased and not
    non-negative: a `mse` below zero means the term is smaller than this many draws can resolve,
    which is a result and not a failure.
    """

    gaps: tuple
    noise: tuple

    @property
    def n(self) -> int:
        return len(self.gaps)

    @property
    def raw(self) -> float:
        """The RMS as measured, with the reference's own noise still in it."""
        return math.sqrt(sum(gap * gap for gap in self.gaps) / self.n) if self.n else 0.0

    @property
    def mse(self) -> float:
        """The noise-corrected mean squared error. May be negative; see the class docstring."""
        if not self.n:
            return 0.0
        return (sum(gap * gap for gap in self.gaps) - sum(self.noise)) / self.n

    @property
    def rms(self) -> float:
        """The corrected RMS, floored at zero because a root of a negative is not reportable."""
        return math.sqrt(max(self.mse, 0.0))

    @property
    def interval(self) -> tuple:
        """
        A 95% interval on `rms`, from the spread of the per-state terms.

        Normal rather than Wilson: this is a mean of squared gaps and not a proportion, so the
        interval comes from the central limit theorem on those terms. Taken on the mean square and
        then rooted, which is why it is not symmetric about `rms`.
        """
        if self.n < 2:
            return (0.0, float('inf'))
        terms = [gap * gap - bit for gap, bit in zip(self.gaps, self.noise)]
        mean = sum(terms) / self.n
        var = sum((one - mean) ** 2 for one in terms) / (self.n - 1)
        half = 1.959963984540054 * math.sqrt(var / self.n)
        return (math.sqrt(max(mean - half, 0.0)), math.sqrt(max(mean + half, 0.0)))

    def under(self, ceiling: float) -> bool:
        """
        Whether the error is **below** `ceiling`, allowing for the sample's own uncertainty.

        The lower end of the interval is what has to clear it, so a sample too small to tell is
        reported as agreement rather than as a failure -- a budget should fail when the error has
        grown, not when the measurement was cheap.
        """
        return self.interval[0] <= ceiling

    def __repr__(self) -> str:
        low, high = self.interval
        return (f'<Budget rms {self.rms:.4f} [{low:.4f}, {high:.4f}] '
                f'raw {self.raw:.4f} over {self.n:,} states>')


def budget_of(samples) -> Budget:
    """
    A `Budget` from `(estimate, truth mean, truth variance, draws)` per state.

    `draws` of zero marks a state whose truth was computed exactly rather than sampled, which
    contributes no noise to subtract -- so exact and sampled references can be mixed in one
    budget without the arithmetic changing.
    """
    gaps, noise = [], []
    for estimate, truth, spread, draws in samples:
        gaps.append(float(estimate) - float(truth))
        noise.append(float(spread) / draws if draws else 0.0)
    return Budget(tuple(gaps), tuple(noise))

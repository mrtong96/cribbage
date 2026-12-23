"""
How many pairs a claim needs, computed before the run (DESIGN.md §4.6, §9.5).

**Splits cancel out of both the numerator and the denominator, so only decisive pairs carry
information.** A pair scored half says nothing about which bot is better, and two strong bots split
most of what they play -- version_4 measured 82% for a one-ply bot against itself. So a budget is
set by how many pairs are expected to be *decisive* and not by how many are played.

With `d` the split rate and `delta` the edge in win rate, the expected test statistic after `n`
pairs is `delta * sqrt(n) / sqrt(1 - d)`. That statistic is written once, in `_reach`, and the two
public questions are the two ways of reading it: how many pairs an edge needs, and what edge a
budget can resolve.

**Two failure modes this exists to prevent**, both version_4's:

  * sizing for the run whose *expectation* just reaches the threshold, which then clears it about
    half the time. `power` asks instead for a run likely to clear it, and costs about 2.3x the
    pairs at 80%;
  * trusting the formula at a high split rate, where it asks for a couple of dozen pairs and means
    it. `FLOOR` is why that cannot be returned.
"""
import math
from dataclasses import dataclass

#: one-sided 95%. A ladder asks "is this one better", not "are these different", so the two-sided
#: form would buy nothing and cost 27% more pairs
CONFIDENCE = 1.6448536269514722

#: `z` for 80% power. Sizing without it means the median run misses the threshold it was sized for
POWER = 0.8416212335729143

#: the fewest decisive pairs worth believing, whatever the formula says. At an 82% split rate the
#: arithmetic asks for about twenty, and twenty decisive pairs is a coin-flip story rather than a
#: measurement -- version_4 shipped that number before noticing
FLOOR = 200


def _reach(split: float, power: float) -> float:
    """
    The statistic both questions are readings of: `z * sqrt(1 - split)`.

    Stated once so that sizing a run and asking what a run can resolve cannot drift apart -- they
    are one formula inverted, and version_5 wrote the inversion out twice.
    """
    if not 0.0 <= split < 1.0:
        raise ValueError(f'a split rate is a probability below one, got {split}')
    return (CONFIDENCE + (POWER if power else 0.0)) * math.sqrt(1.0 - split)


@dataclass(frozen=True, slots=True)
class Budget:
    """What a matchup costs, and the assumptions it was costed under."""

    pairs: int
    decisive: int
    edge: float
    split: float
    power: float
    #: whether `FLOOR` raised this above what the formula asked for, which is worth knowing because
    #: the sizing is then no longer driven by the edge it was given
    floored: bool

    @property
    def games(self) -> int:
        return 2 * self.pairs

    def __repr__(self) -> str:
        return (f'<{self.pairs:,} pairs ({self.decisive:,} decisive) for an edge of '
                f'{self.edge:.3f} at a {self.split:.0%} split rate'
                f'{", floored" if self.floored else ""}>')


def pairs_for(edge: float, split: float, power: float = 0.0, floor: int = FLOOR) -> Budget:
    """
    Pairs needed to resolve `edge` in win rate at a `split` rate, before the run.

    `power` is the probability of actually clearing the threshold, and **zero means "size for the
    expectation"** -- the honest default, because it is what the arithmetic states and anything
    else should be asked for explicitly. `0.8` is the usual ask and costs 2.3x.

    Raises rather than answering for an edge of zero: "how many pairs to detect no difference" has
    no answer, and a large number would read as one.
    """
    if not 0.0 < abs(edge) <= 1.0:
        raise ValueError(f'an edge is a win-rate difference in (0, 1], got {edge}')
    pairs = math.ceil((_reach(split, power) / abs(edge)) ** 2)
    decisive = pairs * (1.0 - split)
    floored = decisive < floor
    if floored:
        #: the floor is on *decisive* pairs, so at a high split rate it buys a great many played
        pairs = math.ceil(floor / (1.0 - split))
        decisive = pairs * (1.0 - split)
    return Budget(pairs, round(decisive), float(edge), float(split), float(power), floored)


def resolvable(pairs: int, split: float, power: float = 0.0) -> float:
    """
    The smallest edge `pairs` can resolve, which is `pairs_for` read the other way round.

    For a budget that is fixed rather than a claim that is: the honest question is then what the
    run can say, not how far short of a chosen threshold it fell.
    """
    if pairs <= 0:
        raise ValueError(f'a budget is a positive number of pairs, got {pairs}')
    return _reach(split, power) / math.sqrt(pairs)


def allocate(matchups: dict, budget: int, power: float = 0.0, floor: int = FLOOR) -> dict:
    """
    Split a fixed budget of pairs across matchups by what each one needs.

    `matchups` maps a key to `(edge, split)`. **A flat allocation wastes most of the budget**:
    version_4 ran 200 pairs on every matchup in a field whose gaps differed by three orders of
    magnitude, when the formula wanted 22 for one of them and thousands for another.

    Scaled to fit rather than truncated, so the shape of the need survives a budget that cannot
    meet it -- a matchup needing ten times another still gets about ten times, and the run
    resolves less everywhere instead of abandoning some matchups without saying so.
    """
    want = {key: pairs_for(edge, split, power, floor).pairs
            for key, (edge, split) in matchups.items()}
    total = sum(want.values())
    if total <= budget:
        return want
    scale = budget / total
    return {key: max(1, int(one * scale)) for key, one in want.items()}

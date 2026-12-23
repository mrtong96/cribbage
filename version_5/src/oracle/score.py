"""
The oracle: real deals, played through the rules, counted (DESIGN.md §7.1).

**Its only job is to be believed.** Everything else in this project is a model of the game; this
plays the game and reports what happened. That is the whole design: version_4's references were
themselves unvalidated, so nine tenths of its debugging compared one derived number against another
and the disagreement never said which side to fix. An oracle is the one node in that graph with an
independent warrant.

**It is allowed to be slow.** It is run against samples, not inside a loop, so nothing here is
compiled and nothing is clever. Where a choice exists between fast and obvious, this module takes
obvious -- a fast oracle that is subtly wrong is worse than no oracle, because everything downstream
would agree with it.

**It imports the rules and nothing from `model/`** (§14.3). That is the constraint that makes it an
oracle rather than a second opinion from the same source: code shared with the thing under test
cannot disagree with it about the shared part.

What it is for, from §7.3's table: pricing the constants and tables a solver reads, and answering
§7.4 -- does a model's reported value match what its own strategy actually scores.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from version_5.src.jit import dealing
from version_5.src.rules import hand as hands
from version_5.src.rules.seats import SEAT_SLOTS, Seat
from version_5.src.rules.size import STANDARD, Size


def deals(count: int, size: Size = STANDARD, seed: int = 0):
    """
    `count` independent deals, reproducibly.

    Through `rules.hand.deal` rather than a sampler of its own: the driver deals to play and this
    deals to measure, and two samplers would mean the oracle was measuring a different game from the
    one being played (§6.5). §14.3 lets the oracle import the rules -- what it may not import is the
    *model*, which is what keeps it independent of the thing under test.
    """
    dealing.seed(seed)
    deck, into = dealing.fresh(size), np.zeros((2, size.dealt), dtype=np.int64)
    return [hands.deal(size, deck, into) for _ in range(count)]


def wilson(hits: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """
    A confidence interval for a rate, by Wilson's method.

    Wilson rather than the normal approximation because §7.4's most useful regime is **near the
    target**, where a rate sits close to zero or one and the normal interval runs outside `[0, 1]`
    and understates the width. §4.6 requires a sampled quantity to carry its interval; this is that
    interval, and quoting a rate without one is what the section forbids.
    """
    if trials <= 0:
        return (0.0, 1.0)
    rate = hits / trials
    spread = z * math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials))
    centre = rate + z * z / (2 * trials)
    scale = 1 + z * z / trials
    return (max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale))


@dataclass(frozen=True, slots=True)
class Observed:
    """
    What a sample of hands actually did, and how sure of it we are.

    Counts rather than rates, because a rate loses the sample size and §4.6 needs both. `rate` and
    `interval` derive what a caller wants to read.
    """

    hands: int
    crossed: dict[Seat, int] = field(default_factory=dict)
    points: dict[Seat, int] = field(default_factory=dict)
    #: hands that ended without either seat reaching the target
    undecided: int = 0

    def rate(self, seat: Seat) -> float:
        """How often this seat crossed the target -- §7.4's empirical value."""
        return self.crossed.get(seat, 0) / max(self.hands, 1)

    def interval(self, seat: Seat) -> tuple[float, float]:
        return wilson(self.crossed.get(seat, 0), self.hands)

    def mean_points(self, seat: Seat) -> float:
        return self.points.get(seat, 0) / max(self.hands, 1)

    def __repr__(self) -> str:
        lo, hi = self.interval(Seat.PONE)
        return (f'<observed {self.hands:,} hands: pone crossed {self.rate(Seat.PONE):.4f} '
                f'[{lo:.4f}, {hi:.4f}], {self.undecided:,} undecided>')


def observe(board: dict[Seat, int], discard, choose, size: Size = STANDARD,
            count: int = 1000, seed: int = 0) -> Observed:
    """
    Play `count` hands from one board and report what happened.

    Args:
        board: the scores before each hand. Every hand starts here -- this measures *a board*,
            not a game, which is what makes §7.4's near-target regime cheap: where one hand
            decides, the answer is a `0` or a `1` and nothing else is in the way.
        discard, choose: the strategies to play. Two callables, exactly as `rules.hand.play` takes.

    Deals are drawn fresh per hand, so the sample is over the deal and the strategies are fixed.
    """
    crossed = {seat: 0 for seat in SEAT_SLOTS}
    points = {seat: 0 for seat in SEAT_SLOTS}
    undecided = 0
    dealing.seed(seed)
    deck, into = dealing.fresh(size), np.zeros((2, size.dealt), dtype=np.int64)

    for _ in range(count):
        played = hands.play(hands.deal(size, deck, into), board, size, discard, choose)
        if played.winner is None:
            undecided += 1
        else:
            crossed[played.winner] += 1
        for award in played.awards:
            points[award.seat] += award.points

    return Observed(count, crossed, points, undecided)


def decides_in_one_hand(board: dict[Seat, int], size: Size = STANDARD) -> bool:
    """
    Whether every hand from this board must end the game, so `observe` measures the board exactly.

    §7.4's first regime, and §7.7's caution attached: this is a **structural** test, not the sampled
    one version_4 quoted. It asks whether a *single point* to either seat would cross, which is the
    bound the rules give (§3.4) -- not whether the smallest observed hand would.
    """
    return all(board[seat] + 1 >= size.target for seat in SEAT_SLOTS)

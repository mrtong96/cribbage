"""
What a review says about one decision (DESIGN.md §12.1, §12.4, §12.5).

**It is the exploitability machinery seen from the other end.** "What did this move cost you" is
`max over actions - value of the action played`, at one decision -- the same per-decision regret
§4.4's `epsilon` aggregates over every hand and every deal. The trainer needs no second model, no
second solver and no second number; it needs the *unaggregated* form of one the solver already
computes.

**Both units on every decision, and neither switches on or off by region** (§12.4). `W` is the
accurate unit and expected points is the teachable one: "that cost you 0.4% of a win" is true and
hard to act on, "you gave up 0.3 points" is less accurate and generalises into the next hand. A
review that changed units halfway up the board would be teaching the design's internals rather than
the game, so a `Cost` carries both or says which is missing and why.

**Nothing is reported below its own uncertainty** (§12.5). A cost smaller than what the model can
resolve at that state is not a cost, it is noise wearing a decimal point -- and saying "these are
within noise of each other" is both honest and more useful to a learner than a false precision
implying a discipline the model does not have. `Doubt` names *which* of three things is responsible,
because a review that says "this board is not fully solved" is worth more than one that says
"results may vary".
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field


#: The two units §12.4 requires on every decision. **One of them is also the unit the model
#: optimised**, and that is the one a cost has to be gated against: `epsilon` is measured in it, and
#: comparing a points cost to a win-probability exploitability is a category error that produces a
#: plausible number. `Review.unit` names which, per review, because it differs by region -- a board
#: inside the band optimises `W` and the EV fallback optimises points (§5.2).
WIN, POINTS = 'win', 'points'


class Doubt(enum.Enum):
    """
    Why a number might be soft. **Named per state rather than hedged uniformly** (§12.5).

    version_4 stated §12.5's rule for a reason that no longer applies -- its `W` came from a sampled
    transition kernel, so every trainer number was a difference of two estimates. version_5 solves
    each board, so the uncertainty that remains is knowable and attributable, and these are the
    three things it can be.
    """

    #: read from a solved board, exactly. The cost is as good as the model is.
    NONE = 'exact'
    #: estimated by rollout, and the estimate's own standard error is carried beside it (§12.6)
    SAMPLED = 'sampled'
    #: the board's own exploitability bounds what any cost here can mean (§8.6)
    UNCONVERGED = 'the board did not converge'
    #: outside the sweep, so this is the EV model priced in a unit it was not optimised for (§5.2)
    FALLBACK = 'outside the swept band'


@dataclass(frozen=True, slots=True)
class Cost:
    """
    What one alternative gives up against the best action, in both units.

    Zero for the best action itself, positive for everything else -- a cost is what you *lost*, so
    the sign is the same for both seats and a reader never has to remember whose differential this
    is. §4.2 keeps values as the pone's throughout; this is the one place that convention is
    deliberately dropped, because a learner is not a solver.

    `error` is the standard error of `win` where it was sampled, and zero where it was read. It is
    what §12.5's rule tests against, so it is carried rather than recomputed.
    """

    #: what was done. **A tuple for a discard and an `int` for a lay**, because §5.3's two
    #: decisions are genuinely different shapes -- a throw is `thrown` cards and a play is one.
    #: `Review.same` is the only place the two are compared, so the difference is handled once
    action: object
    #: win probability given up. The accurate unit (§12.4), and `nan` where no solved board
    #: supplies it -- **not zero**, because zero is a real cost and means "this was as good"
    win: float
    #: expected points given up. The teachable unit, and an approximation knowingly so
    points: float
    error: float = 0.0
    doubt: Doubt = Doubt.NONE

    @property
    def priced(self) -> bool:
        """Whether the win column is real here, rather than absent (§12.5's third source)."""
        return self.win == self.win

    def amount(self, unit: str) -> float:
        """This cost in one unit. `unit` is `'win'` or `'points'`."""
        return self.win if unit == WIN else self.points

    def __repr__(self) -> str:
        got = (f'{self.action}: {self.points:+.3f} pts' if not self.priced
               else f'{self.action}: {self.win:+.4f} W, {self.points:+.3f} pts')
        if self.error:
            got += f' +/- {self.error:.4f}'
        return f'<{got}{"" if self.doubt is Doubt.NONE else "  " + self.doubt.value}>'


@dataclass(frozen=True, slots=True)
class Review:
    """
    One decision, priced. The per-decision term §4.4's `epsilon` aggregates (§12.1).

    Produced whether or not anyone is looking (§13.2), which is what makes spectating a bot game and
    playing one produce the same analysis, and what makes the trainer, the debugger and the gap
    measurement one code path rather than three.
    """

    #: 'discard' or 'play' -- §5.3's event 0 or event 3
    kind: str
    board: tuple
    seat: object
    #: what was actually done
    chosen: tuple
    #: every alternative, best first. The best one costs zero by construction
    costs: tuple
    doubt: Doubt = Doubt.NONE
    #: the model's own exploitability at this board, which bounds every cost here (§8.6). **In
    #: `unit`**, because that is what the head measured it in
    epsilon: float = 0.0
    #: which unit this model optimised, and therefore which one a cost is gated against
    unit: str = WIN
    note: str = ''
    #: the `PlayerState` this decision was made from, or `None` where nothing kept it.
    #:
    #: **For showing a mistake back, which is the only thing that can explain one.** "You gave up
    #: 2.47 points on the discard" is a verdict; the six cards it was made from is the lesson, and
    #: a review that cannot produce them leaves a learner with a number and no position. Carried
    #: as a reference rather than a copy -- the state already exists and is immutable (§6.1) --
    #: and defaulted to `None` so a caller pricing in bulk pays nothing for it.
    snapshot: object = None

    @staticmethod
    def same(one, other) -> bool:
        """
        Whether two actions are the same one, whatever shape they are.

        **One place, because there are two shapes.** A discard is a tuple of thrown cards and a lay
        is a single `int`; an earlier version compared them with `tuple(...)` on both, which worked
        for every discard and raised on the first lay it ever saw. Order does not distinguish a
        throw either, so the comparison is on the sorted contents.
        """
        def key(got):
            return tuple(sorted(got)) if isinstance(got, (tuple, list, set)) else (got,)

        return key(one) == key(other)

    @property
    def best(self):
        return self.costs[0].action

    @property
    def took_best(self) -> bool:
        return self.same(self.chosen, self.best)

    @property
    def cost(self) -> Cost:
        """What the chosen action gave up. Zero when it was the best."""
        for one in self.costs:
            if self.same(one.action, self.chosen):
                return one
        raise KeyError(f'{self.chosen} is not among the alternatives priced here')

    def given_up(self) -> float:
        """What the chosen action cost, **in the unit this model optimised**."""
        return self.cost.amount(self.unit)

    def reportable(self, floor: float = 0.0) -> bool:
        """
        Whether this is worth telling a learner about (§12.5).

        Three ways to be unreportable and they are different: the chosen action *was* the best; the
        cost is inside the estimate's own error; or the cost is under the board's own exploitability,
        where the model cannot tell these apart either. A trainer that reported any of them would be
        teaching its own noise.

        **Gated in `unit`, which is the whole point of carrying it.** An earlier version tested the
        win column always, so a review with no solved board -- where that column does not exist --
        found every cost to be zero and reported nothing, including one worth 2.2 points.
        """
        if self.took_best:
            return False
        got = self.given_up()
        if got != got:
            return False
        if self.cost.error and got <= 2.0 * self.cost.error:
            return False
        return got > max(floor, self.epsilon)

    def ranked(self, most: int = None) -> tuple:
        return self.costs if most is None else self.costs[:most]

    def __repr__(self) -> str:
        if self.took_best:
            return f'<{self.kind} at {self.board}: took the best line>'
        got = self.cost
        if not self.reportable():
            return (f'<{self.kind} at {self.board}: {self.chosen} is within noise of '
                    f'{self.best}>')
        both = (f'{got.points:.3f} pts' if not got.priced
                else f'{got.win:.4f} W / {got.points:.3f} pts')
        return f'<{self.kind} at {self.board}: {self.chosen} cost {both} against {self.best}>'


def totals(reviews) -> tuple:
    """
    `(win, points, reached)` over a set of reviews. Costs add over decisions (§12.1).

    **The win column is summed over the decisions that have one, and `reached` counts them.** The
    two wrong ways to do this are instructive. Summing an absent cost as zero makes a session over a
    partly swept lattice report itself as better than it was. Propagating `nan` instead -- which an
    earlier version did -- is arithmetically correct and useless: one hand outside the band poisons
    the total, and since most hands are outside the band that is the ordinary case rather than the
    exceptional one, so the column a learner is shown is `nan` almost always.

    Carrying the coverage beside the sum keeps both properties: the number is over a stated set of
    decisions, so it cannot be mistaken for the whole game, and the part that is known is not thrown
    away because another part is missing.
    """
    costs = [one.cost for one in reviews]
    priced = [one for one in costs if one.priced]
    return (sum(one.win for one in priced), sum(one.points for one in costs), len(priced))


def given_up(reviews) -> str:
    """
    The `... given up` phrase both session reports end with, **over the decisions it can name**.

    **Summed over the reportable decisions, not over all of them**, and the reason is §12.5 rather
    than presentation. A cost under the board's own bar is one the model cannot tell from zero, so
    a dozen of them added together is not a small leak -- it is accumulated model error wearing a
    total. It also cannot be reconciled: a report that lists three mistakes worth 4.07 and then
    announces 6.16 invites the reader to hunt for the missing 2.09, which does not exist as
    anything they did.

    So the headline is what was actually shown, and what was not shown is counted beside it.
    `totals` still sums over everything, for a caller that wants §12.1's raw decomposition.
    """
    worth = [one for one in reviews if one.reportable()]
    if not worth:
        return f'nothing above the bar, over {len(reviews)} decision(s)'
    win, points, reached = totals(worth)
    got = f'{points:.2f} pts given up over {len(worth)} of {len(reviews)} decision(s)'
    if reached:
        got += f', {win:.4f} W across {reached} priced against a board'
    return got


@dataclass
class Reviewing:
    """
    A reviewing wrapper around **any** player: bot, human, uniform (§13.2).

    version_3's device, carried directly. The wrapper asks the advisor to price the position,
    records the review, then delegates the decision **untouched** -- so spectating a bot game
    produces the same analysis as playing one, and the driver needs no knowledge that review exists.

    Delegation is the whole contract: this must not be able to change what is played. It holds no
    path from a review back to a move, which is the same shape of guarantee §12.3 makes about
    exposing per-action values.
    """

    player: object
    advisor: object
    reviews: list = field(default_factory=list)
    #: skip pricing where nothing was chosen -- a lay with one legal card is not a decision (§5.10)
    forced: int = 0
    #: decisions the advisor declined to price. **Counted, not swallowed**: a discard-only advisor
    #: is legitimate (§13.3's drill), but a session report that did not say which decisions went
    #: unpriced would imply a review that did not happen
    unpriced: int = 0

    def reseed(self, seed):
        self.player.reseed(seed)
        return self

    def _record(self, got) -> None:
        if got is None:
            self.unpriced += 1
        else:
            self.reviews.append(got)

    def discard(self, state) -> tuple:
        got = self.player.discard(state)
        self._record(self.advisor.discard(state, got))
        return got

    def choose(self, state) -> int:
        legal = state.legal
        got = self.player.choose(state)
        if len(legal) == 1:
            self.forced += 1
            return got
        self._record(self.advisor.choose(state, got))
        return got

    @property
    def mistakes(self) -> list:
        """Reviews worth showing, which is not the same as decisions that were not the best."""
        return [one for one in self.reviews if one.reportable()]

    def total(self) -> tuple[float, float]:
        """What this wrapper gave up, in both units. `totals` has the coverage rule."""
        win, points, _ = totals(self.reviews)
        return win, points

    @property
    def reached(self) -> int:
        """How many of these decisions the win column reaches (§12.5's third source)."""
        return totals(self.reviews)[2]

    def __repr__(self) -> str:
        got = (f'<reviewing {type(self.player).__name__}: {len(self.reviews)} priced, '
               f'{len(self.mistakes)} worth reporting, {given_up(self.reviews)}')
        if self.unpriced:
            got += f', {self.unpriced} not priced'
        if self.forced:
            got += f', {self.forced} forced'
        return got + '>'

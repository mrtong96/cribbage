"""
What a review says about one decision (DESIGN.md §4.6b; version_5 §12.1, §12.4, §12.5).

**It is the exploitability machinery seen from the other end.** "What did this move cost you" is
`max over actions - value of the action played`, at one decision -- the per-decision regret
`epsilon` aggregates over every hand. The trainer needs no second model and no second number, only
the unaggregated form of one the solver already computes.

**Both units on every decision, and neither switches on or off by region.** `W` is the accurate unit
and expected points the teachable one, so a `Cost` carries both or says which is missing. Points
come from the EV model, which answers everywhere; `W` from a board model, which answers where the
band reaches. The two are two objectives over one path (§4.6), not two mechanisms.

**Nothing is reported below its own uncertainty.** A cost under the board model's own `epsilon` for
the seat that chose, or inside a sampled estimate's error, is one the model cannot tell from zero.
`Doubt` names which applies, because "this board is outside the band" is worth more to a learner
than "results may vary".

**Errors are named in chess's terms, each unit by its own objective** (`severity`): every
deviation from the model is an *inaccuracy*; one outside the band of confidence is a *mistake*;
and a mistake costing a point or more where the EV model answers, or five points of win
probability where a board model does, is a *blunder*.

**Carried from version_5, and so are the defects it records.** A review is gated in the unit the
answering model optimised -- testing the win column always found every cost zero where no board
was solved, and reported nothing, including a cost of 2.2 points. Totals sum the win column over
the decisions that have one and say how many, since summing an absent cost as zero flatters a
session and propagating `nan` throws away what is known.
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

WIN, POINTS = 'win', 'points'

#: what an error is called, in chess's terms, **each unit by its own objective**. An *inaccuracy*
#: is any deviation from the model's best; a *mistake* is one outside the band of confidence; a
#: *blunder* is a mistake that costs at least `BLUNDER[unit]`: a point where the EV model answers,
#: five points of win probability where a board model does -- because by the boards a board model
#: covers, winning is the objective and points are not
BEST, INACCURACY, MISTAKE, BLUNDER = 'best', 'inaccuracy', 'mistake', 'blunder'
#: a lay that beat the model's own card by more than its error, on a recheck: told, never charged
GAP = 'model gap'
#: a decision the EV model priced past `HORIZON`: told, never charged
ENDGAME = 'endgame'
#: a decision the model's own play almost never reaches (`UNTRAINED`): told, never charged
UNRELIABLE = 'unreliable'
BLUNDER_AT = {POINTS: 1.0, WIN: 0.05}

#: **past this score the EV model is not a reference.** Where no board model answers, the review
#: falls back to the EV model, which reads no board; near 121 the race decides -- a dealer on 118
#: keeping for the pegging against a pone who counts out first is right, and the EV model calls it
#: a blunder. So once either seat is past this many points at the deal, an EV-priced decision is
#: shown and not counted. A board model's review at a board it covers still counts: it plays the
#: race. The user's line, from where play starts to bend toward the board
HORIZON = 90

#: **how far the head can be trusted at a decision**, by how often the model's own play reaches it
#: (`Solved.line`: both seats' reach, this seat's holding and the opponent's lays). Measured over
#: the whole window (`runs/node-gaps.py`): above `CONFIDENT` the mean local gap is 0.014 and that
#: tier is 97.4% of play, from `UNTRAINED` to `CONFIDENT` 0.057, below `UNTRAINED` 0.45. Own reach
#: alone, with cut-offs of 1e-4 and 1e-5, separated less cleanly (0.022 over 96.1% of play)
CONFIDENT, UNTRAINED = 1e-6, 1e-7
STANDARD, LOW_CONFIDENCE = 'standard', 'low confidence'

#: worst first, for ranking and for tallies
SEVERITIES = (BLUNDER, MISTAKE, GAP, ENDGAME, UNRELIABLE, INACCURACY, BEST)

#: how each unit is named where a total is read
UNIT_NAMES = {POINTS: 'points, where the EV model answers',
              WIN: 'win rate, where a board model answers'}


class Doubt(enum.Enum):
    """Why a number might be soft, named per state rather than hedged uniformly."""

    #: read off a model that was solved at this board, and gated on its `epsilon`
    NONE = 'solved at this board'
    #: estimated by sampling, and gated on its own standard error
    SAMPLED = 'sampled'
    #: the EV model answering at a board it was not solved for: points only, no `W`
    FALLBACK = 'EV model'


def key(action) -> tuple:
    """
    One action's identity, whatever shape it is. **One place, because there are two shapes**: a
    throw is cards and a lay is one card, and order does not distinguish a throw.
    """
    return tuple(sorted(int(one) for one in action)) if isinstance(action, (tuple, list)) \
        else (int(action),)


@dataclass(frozen=True, slots=True)
class Cost:
    """
    What one alternative gives up against the best action in each unit: never negative where
    read exactly, and signed where sampled against a reference, since noise has both signs.

    `win` is `nan` where no board model priced it. `error` is the standard error of `amount(unit)`
    where it was sampled and zero where it was read.
    """

    action: object
    win: float
    points: float
    error: float = 0.0

    @property
    def priced(self) -> bool:
        """Whether the win column is real here, rather than absent."""
        return self.win == self.win

    def amount(self, unit: str) -> float:
        return self.win if unit == WIN else self.points


@dataclass(frozen=True, slots=True)
class Review:
    """
    One decision, priced, with every alternative's cost ranked best first in `unit`.

    `unit` is the objective the answering model optimised -- `W` at a board the band covers,
    points elsewhere -- and is what the reportable rule is tested in. `epsilon` is that model's own
    exploitability for the seat that chose, in the same unit. `standing` is the field's `Standing`
    at the board, carried so a renderer can say which model answered and which round of it.
    """

    kind: str
    board: tuple
    seat: object
    chosen: object
    costs: tuple
    unit: str
    doubt: Doubt = Doubt.NONE
    epsilon: float = 0.0
    standing: object = None
    snapshot: object = None
    #: the action costs are measured from, where that is the model's own and not the cheapest: a
    #: sampled lay's costs are signed from the card the model would lay (`rollout.preferred`), so
    #: another card may read cheaper by noise without becoming the best
    reference: object = None
    #: `(cost, error, worlds)` where a lay first read cheaper than `reference` and was priced
    #: again over fresh worlds; the chosen card's `Cost` already carries the recheck's numbers
    recheck: tuple = None
    #: how often the answering model's own play reaches this decision (`Solved.line`), at every
    #: lay: past the window it is where the window left it, since the tail's exact search still
    #: reads the beliefs and continuation the window's lays set up. `None` at a discard
    reach: float = None

    @property
    def best(self):
        return self.costs[0].action if self.reference is None else self.reference

    @property
    def took_best(self) -> bool:
        """
        The best action, or one priced exactly level with it. A served discard prices the hand's
        suit class (`discard.suit_canonical`), so throws a suit swap maps onto each other cost
        exactly the same and either is the best; the sharp rule splits between them. Only a cost
        read exactly can tie -- a sampled one carries an error and is judged by `reportable`.
        """
        if key(self.chosen) == key(self.best):
            return True
        if self.reference is not None:
            return False
        got = self.cost
        return not got.error and got.amount(self.unit) == 0.0

    @property
    def cost(self) -> Cost:
        """What the chosen action gave up. Zero when it was the best."""
        want = key(self.chosen)
        for one in self.costs:
            if key(one.action) == want:
                return one
        raise KeyError(f'{self.chosen} is not among the alternatives priced here')

    def given_up(self) -> float:
        """What the chosen action cost, in the unit the answering model optimised."""
        return self.cost.amount(self.unit)

    def charged(self) -> float:
        """
        What a total counts for this decision: `given_up`, never below zero, because against a
        balanced opponent no card beats the model's own (`tally`). NaN stays NaN.
        """
        got = self.given_up()
        return got if not got < 0.0 else 0.0

    @property
    def disagree(self) -> bool:
        """
        Whether the two units name different best actions (version_5 §12.2's moment).

        Where the EV-best and the `W`-best differ is where position is being taught, so a renderer
        wants to know it without recomputing either ranking.
        """
        priced = [one for one in self.costs if one.priced]
        if not priced:
            return False
        by_win = min(priced, key=lambda one: one.win)
        by_points = min(self.costs, key=lambda one: one.points)
        return key(by_win.action) != key(by_points.action)

    def reportable(self, floor: float = 0.0) -> bool:
        """
        Whether this is worth telling a learner about.

        Three ways not to be, and they are different: the chosen action was the best; the cost is
        inside a sampled estimate's own error; or the cost is under the model's own `epsilon` at
        this board for this seat, where the model cannot tell the two apart either.
        """
        if self.took_best:
            return False
        got = self.given_up()
        if got != got:
            return False
        if self.cost.error and got <= 2.0 * self.cost.error:
            return False
        return got > max(floor, self.epsilon)

    @property
    def confidence(self) -> str:
        """`STANDARD`, `LOW_CONFIDENCE`, or `UNRELIABLE`, by `reach` (`CONFIDENT`, `UNTRAINED`)."""
        if self.reach is None or self.reach >= CONFIDENT:
            return STANDARD
        return LOW_CONFIDENCE if self.reach >= UNTRAINED else UNRELIABLE

    def behind_rollouts(self) -> float:
        """What the chosen action gave up against the cheapest priced, not against `reference`."""
        unit = self.unit
        return self.cost.amount(unit) - min(one.amount(unit) for one in self.costs)

    @property
    def endgame(self) -> bool:
        """Whether the EV model answered past `HORIZON`, where it is no reference (`ENDGAME`)."""
        return self.doubt is Doubt.FALLBACK and max(self.board) > HORIZON

    @property
    def erred(self) -> bool:
        """
        Whether this was an error at all: it gave up something **in the unit the answering model
        optimised**. At a covered board a split that is best in `W` and costs points is the right
        play, so it is not an inaccuracy however the points column reads. **Past `HORIZON` an
        EV-priced decision is never one**, so no total counts it.
        """
        return not self.endgame and self.confidence != UNRELIABLE and self._gave_up()

    def _gave_up(self) -> bool:
        got = self.given_up()
        if got != got:
            return False
        #: **a deviation from a reference is an inaccuracy whatever its sign**: the sampled
        #: cost of leaving the model's card may come out negative, and dropping those from the
        #: sum would rebuild the bias the reference was chosen to remove
        return got > 0.0 or (self.reference is not None and not self.took_best)

    @property
    def severity(self) -> str:
        """
        `best`, or what kind of error, **in the unit the answering model optimised**: an
        `inaccuracy` the model cannot tell from noise, a `mistake` outside the band, a `blunder`
        where that mistake costs `BLUNDER_AT[unit]` or more. Past `HORIZON` under the EV model, what
        would have been a mistake or a blunder is `ENDGAME`, and the rest is `BEST`.
        """
        if self.endgame:
            return ENDGAME if self._gave_up() and not self.gap and self.reportable() else BEST
        if self.confidence == UNRELIABLE:
            #: the head's card is no reference here, so neither a mistake nor a model gap is real:
            #: what is told is the chosen card against the rollouts' own best, outside their error
            behind = self.behind_rollouts()
            return UNRELIABLE if behind > 2.0 * self.cost.error and behind > 0.0 else BEST
        if not self.erred:
            return BEST
        if self.gap:
            return GAP
        if not self.reportable():
            return INACCURACY
        return BLUNDER if self.given_up() >= BLUNDER_AT[self.unit] else MISTAKE

    @property
    def gap(self) -> bool:
        """
        Whether the chosen card beat the model's own by more than twice the recheck's error: a
        spot the model is wrong about, not noise. Only a recheck can say so -- the first pricing
        was selected for reading cheap, so its own number is not evidence.
        """
        if self.recheck is None:
            return False
        got, error, _ = self.recheck
        return got < -2.0 * error

    @property
    def shown(self) -> bool:
        """Whether a learner is told: every mistake, blunder, model gap, endgame and unreliable."""
        return self.severity in (MISTAKE, BLUNDER, GAP, ENDGAME, UNRELIABLE)


def ranked(costs, unit: str) -> tuple:
    """Costs ordered cheapest first in `unit`, which puts the best action first."""
    return tuple(sorted(costs, key=lambda one: (one.amount(unit), key(one.action))))


def costs_of(points: dict, win: dict = None) -> tuple:
    """
    Every action's `Cost`, from each unit's values **oriented to the seat that chose**.

    Each column is measured from its own best, so both are non-negative and a reader never has to
    remember whose differential a number is in. `win` may be `None` where no board model priced
    the decision; every action then carries `nan` in that column.
    """
    top_p = max(points.values())
    top_w = max(win.values()) if win else math.nan
    out = []
    for action, value in points.items():
        w = top_w - win[action] if win else math.nan
        out.append(Cost(action, w, top_p - value))
    return tuple(out)


def totals(reviews) -> tuple:
    """
    `(win, points, reached)` over a set of reviews: the win column summed over the decisions that
    have one, and `reached` counting them, so the number is never mistaken for the whole game.
    """
    costs = [one.cost for one in reviews]
    priced = [one for one in costs if one.priced]
    return (sum(one.win for one in priced), sum(one.points for one in costs), len(priced))


def tally(reviews, hands: int = None) -> str:
    """
    What a set of decisions gave up **according to the bot**: per unit, the total leak and then
    what it is made of, so every part is visible and the parts add up to the total.

    **Two systems, not one exchange.** Where the EV model answers, an error is points and the
    total is points, per hand where `hands` is given. Where a board model answers, the objective
    is winning, so the total is win probability summed as it was given up -- a decision priced in
    `W` contributes nothing to the points total, because at those boards points are not what is
    being played for.

    **No card is credited for beating the model.** The question a review answers is what a
    decision costs against a balanced opponent, and there nothing beats the model's own card: a
    sampled lay reading *cheaper* than the reference is rollout noise, a mixture's near-equal
    alternative, or a spot the model is wrong about -- not points the player won. Those count as
    zero (`Review.charged`), get a line of their own marked not counted (split by the recheck
    into noise and `GAP`s), and the bot's own
    baseline is measured under the same rule, so the bias of clipping is subtracted along with
    the rest of what the reviewer charges a perfect copy of the bot. The last line splits the
    total between discards and lays.
    """
    reviews = list(reviews)
    if not reviews:
        return 'no decisions priced'
    lines = []
    for unit in (POINTS, WIN):
        mine = [one for one in reviews if one.unit == unit]
        if not mine:
            continue

        def amount(value):
            return f'{value:+.2f} pts' if unit == POINTS else f'{value:+.4f} W'

        def part(label, some, spend=Review.charged):
            return f'  {label}: {len(some)}, {amount(sum(spend(one) for one in some))}'
        errors = [one for one in mine if one.erred]
        total = sum(one.charged() for one in errors)
        head = f'{UNIT_NAMES[unit]}: {amount(total)} given up in all'
        if hands and unit == POINTS:
            head += f' ({total / hands:+.2f} a hand)'
        head += (f', {len(errors)} inaccurac{"y" if len(errors) == 1 else "ies"} in '
                 f'{len(mine)} decision(s)')
        lines.append(head)
        for kind in (BLUNDER, MISTAKE):
            lines.append(part(f'{kind}s', [one for one in errors if one.severity == kind]))
        quiet = [one for one in errors if one.severity == INACCURACY]
        lines.append(part('inside the band', [one for one in quiet if one.given_up() >= 0.0]))
        better = [one for one in quiet if one.given_up() < 0.0]
        if better:
            lines.append(part('lays within noise of the model\'s own card, reading better '
                              '(not counted)', better, Review.given_up))
        gaps = [one for one in errors if one.severity == GAP]
        if gaps:
            lines.append(part('model gaps, your lay beating the model\'s card on a recheck '
                              '(not counted)', gaps, Review.given_up))
        late = [one for one in mine if one.severity == ENDGAME]
        if late:
            lines.append(part(f'past {HORIZON}, where the EV model is no reference (not counted)',
                              late, Review.given_up))
        untrained = [one for one in mine if one.severity == UNRELIABLE]
        if untrained:
            lines.append(part('unreliable: off the model\'s trained lines, behind the rollouts\' '
                              'best (not counted)', untrained,
                              Review.behind_rollouts))
        low = [one for one in errors if one.confidence == LOW_CONFIDENCE]
        if low:
            lines.append(part('of the counted, low confidence', low))
        split = []
        for kind in ('discard', 'lay'):
            some = [one for one in mine if one.kind == kind]
            if some:
                got = sum(one.charged() for one in some if one.erred)
                split.append(f'{kind}s {amount(got)} over {len(some)}')
        lines.append('  by decision: ' + ', '.join(split))
    return '\n'.join(lines)

@dataclass
class Reviewing:
    """
    A reviewing wrapper around **any** player: bot, person, uniform (version_5 §13.2).

    Asks the advisor to price the position, records the review, then hands back the player's own
    choice **untouched** -- so spectating a bot game produces the same analysis as playing one, and
    the driver needs no knowledge that review exists. It holds no path from a review to a move.

    It answers `choose` and `reseed`, which is all `game/driver.py` asks of a seat.
    """

    player: object
    advisor: object
    reviews: list = field(default_factory=list)
    forced: int = 0
    unpriced: int = 0

    @property
    def name(self) -> str:
        return getattr(self.player, 'name', type(self.player).__name__)

    def reseed(self, value: int) -> None:
        self.player.reseed(value)

    def choose(self, state):
        got = self.player.choose(state)
        if state.starter is not None and len(state.legal()) == 1:
            self.forced += 1
            return got
        review = self.advisor.review(state, got)
        if review is None:
            self.unpriced += 1
        else:
            self.reviews.append(review)
        return got

    @property
    def shown(self) -> list:
        """The mistakes and blunders: what a learner is told about."""
        return [one for one in self.reviews if one.shown]

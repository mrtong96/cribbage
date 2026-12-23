"""
The discard, priced off the solved play (DESIGN.md §5.4, §5.1, §10.1).

Event 0 of §5.3 and the hero's only decision before the play: six cards are held, two are thrown, and
the fifteen ways to split them are ranked by the **same expression the play maximizes** (§5.1):

```
V(k, t, seat)  =  sum over c  of  P(crib scores c | t, seat) * U(k, c, seat)
```

**Not a second kind of problem.** §5.4's whole point is that the discard and the play are one design
with one objective parameter -- version_3 and version_4 both grew a stage 1 and a stage 2 that then
had to be reconciled. Here the throw enters only through `crib.Crib`, the keep only through `U`, and
`U` reads the play's value out of a solved `Head` rather than assuming one.

**`U` is a parameter, and this module ships the expected-points one.** Under `f = points_h -
points_v` the terms are independent and add -- hand, crib, heels, play -- which is the shape
version_3's EV discard has and `additive` is. Win probability is not linear, so the *distribution* of
`c` matters rather than its mean, and M13 substitutes a different `U` against the same table. The
sum over `c` is therefore written out in full even though an affine `U` collapses it: the collapse is
a property of the objective, not of the code, and a test pins that the two agree.

**What version_4 got wrong here, and why the coupling is load-bearing.** Its pegging value defaulted
to zeros, so every discard it made was priced believing a keep pegs the same as any other. `Pegging`
exists so that a keep cannot be valued without a head having been solved for it.

**One approximation enters here and §10.1 names it.** The factorization treats the crib's
contribution and the play as conditionally independent given the keep when they share the starter.
It is not hidden inside a constant: `report` measures it against a direct evaluation.

**The crib no longer marginalises the opponent away.** `crib.Crib` is a joint over both throws,
blocked by what this seat holds and weighted by the opponent's own policy -- the two corrections
version_3 and version_4 both carried and version_5 did not until they were measured at 0.186 and
0.522 points. The marginal that preceded it is the same contraction with `held` set to the throw
alone, which is the clearest available statement of what it was assuming.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from version_5.src.jit.hand import PER_HEELS
from version_5.src.model.crib import Crib
from version_5.src.model.head import index_of_keep
from version_5.src.model.shows import Shows
from version_5.src.rules import show
from version_5.src.rules.cards import deck_of, is_jack, rank_of
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import Size


def sign_of(seat: Seat) -> int:
    """`+1` if the crib and the heels come to this seat, `-1` if they go to the other one."""
    return 1 if seat is Seat.DEALER else -1


def class_of(cards, size: Size) -> tuple[int, ...]:
    """
    The keep class the head indexes by: the rank multiset (§6.3's *play* quotient).

    **This is the coarsest of §6.3's ladder and it is the right one here**, because it is what
    `holdings_of` builds the head's axes from and the play reads no suit at all. It is emphatically
    *not* the right class for the show -- that needs `(ranks, is_flush, jack suits)`, and taking this
    one for the show is the specific mistake that cost version_4 +0.064 through nobs.
    """
    return tuple(sorted(rank_of(card, size) for card in cards))


def cribs(unseen, throw, size: Size):
    """
    Every `(crib, starter)` the cut and the opponent's throw can produce from `unseen`.

    One loop with two callers -- the basis, which conditions `unseen` on the throw, and `report`,
    which conditions it on all six cards. **That difference is the whole of §10.1's approximation**,
    so it belongs in what the caller passes rather than in two copies of the enumeration that could
    drift apart in some other way as well.
    """
    for position, starter in enumerate(unseen):
        rest = unseen[:position] + unseen[position + 1:]
        for other in combinations(rest, size.thrown):
            yield tuple(throw) + other, starter


class Pegging:
    """
    What a keep is worth to play, read off a solved `Head` (§5.4).

    The head values a *pair* of keep classes, so a single keep's value is the conditional expectation
    over what the opponent is holding -- taken under the same joint prior the head was solved
    against, because a keep's pegging value and the distribution of keeps it faces are the fixed
    point §5.8's board loop alternates over, not a pipeline with one direction.

    **Values are the pone's differential throughout** (§4.2), so the dealer's is the negation. That
    sign is applied once, here, rather than at each of the fifteen call sites.
    """

    __slots__ = ('size', 'keys', 'pone', 'dealer')

    def __init__(self, matrix: np.ndarray, keeps: np.ndarray, size: Size):
        self.size = size
        self.keys = index_of_keep(size)
        weights = np.asarray(keeps, dtype=np.float64)
        matrix = np.asarray(matrix, dtype=np.float64)

        # a keep class with no prior mass has no conditional expectation. It reads zero rather than
        # dividing by nothing -- and it is a keep the head was never asked about, so any other
        # answer would be inventing one
        rows = weights.sum(axis=1)
        cols = weights.sum(axis=0)
        self.pone = np.where(rows > 0, (weights * matrix).sum(axis=1) / np.maximum(rows, 1e-30), 0.0)
        self.dealer = -np.where(cols > 0,
                                (weights * matrix).sum(axis=0) / np.maximum(cols, 1e-30), 0.0)

    @classmethod
    def of(cls, head) -> 'Pegging':
        """From a solved head, under its average strategy and its own keep prior."""
        return cls(head.pegging(), head.keeps, head.size)

    def arrays(self) -> dict:
        """
        What a round stores so this can be rebuilt without a head: the two contracted vectors.

        **Not the matrix.** `__init__` contracts `[pone keep, dealer keep]` against the keep joint
        into one expectation per keep class and keeps only that, so the matrix is 26.5 MB of
        intermediate and these are 29 KB of answer.

        Contracting at write time also removes an off-by-one a reader could not see. `of` pairs the
        matrix with `head.keeps` -- the belief the head was *solved against* -- while the belief a
        round checkpoints is the *blended* one the next round will use (§5.9). Storing the matrix
        would invite pairing it with the wrong one; storing the result cannot be paired at all.
        """
        return {'pegging_pone': self.pone, 'pegging_dealer': self.dealer}

    @classmethod
    def restored(cls, arrays, size: Size) -> 'Pegging':
        """The inverse of `arrays`, for a trainer or a bot with no solved head (§12.6)."""
        got = cls.__new__(cls)
        got.size = size
        got.keys = index_of_keep(size)
        got.pone = np.asarray(arrays['pegging_pone'], dtype=np.float64)
        got.dealer = np.asarray(arrays['pegging_dealer'], dtype=np.float64)
        return got

    def value(self, keep, seat: Seat) -> float:
        """This keep's expected pegging differential to `seat`."""
        index = self.keys[class_of(keep, self.size)]
        return float(self.pone[index] if seat is Seat.PONE else self.dealer[index])

    def __repr__(self) -> str:
        return f'<Pegging over {len(self.keys)} keep classes>'


@dataclass(frozen=True, slots=True)
class Terms:
    """
    Everything about a candidate that does **not** depend on what the crib scores.

    Separated because that is exactly §5.4's factorization: the throw enters only through the crib's
    distribution and the keep only through here, which is what makes fifteen candidates a matrix
    product rather than fifteen evaluations.
    """

    #: the hero's own show, averaged over the starter -- exact, and conditioned on all six cards
    hand: float
    #: the pegging differential from the solved head, already signed for the seat
    play: float
    #: the dealer's two for a jack, signed for the seat and weighted by how often the starter is one
    heels: float
    #: the villain's expected show. A constant under §10.1's marginal, so it cannot change the
    #: ranking -- carried so that a reported value is a differential and not a half of one (§7.4)
    villain: float = 0.0


def additive(terms: Terms, crib, seat: Seat):
    """
    §5.1's leaf one event earlier, under expected points: the terms are independent and they add.

    This is the `U(k, c, seat)` of §5.4 for `f = points_h - points_v`, and the only part of the
    discard that knows which objective is running. M13 substitutes a different one against the same
    table; nothing else in this module changes.

    **`crib` is the whole score axis at once, not one score.** The sum over `c` is `width` terms per
    candidate and fifteen candidates per hand, so calling this per score put the objective's own
    dispatch on the critical path -- it measured as the largest single cost of a decision once the
    crib contraction was compiled. Taking an array keeps §5.4's sum exact and general while paying
    for it once: `U` stays a parameter, it just answers in bulk.
    """
    return terms.hand + terms.play + terms.heels + sign_of(seat) * np.asarray(crib) - terms.villain


def show_only(terms, crib, seat):
    """
    §9.8's second rung: **the keep's own show, and nothing else.**

    The weakest thing that is still trying. It cannot tell a throw that feeds the opponent's crib
    from one that does not, because the crib does not enter -- which is what makes the gap to
    `own_crib` the worth of taking your own crib into account.

    Returned over the crib axis like every other objective even though it is constant along it, so
    `rank`'s matrix product is the same shape whichever objective is running. A crib row sums to
    one, so a constant vector contracts to that constant.
    """
    return terms.hand + np.zeros_like(np.asarray(crib, dtype=np.float64))


def own_crib(terms, crib, seat):
    """
    §9.8's third rung: the show, plus the crib **only when it is yours.**

    The commonest way to half-learn the discard: a player counts what their own crib might make
    and never counts what they are handing over. `seat` is what makes it expressible, and it is
    already a parameter of every objective for exactly this kind of reason.
    """
    got = np.asarray(crib, dtype=np.float64)
    return terms.hand + (got if seat is Seat.DEALER else np.zeros_like(got))


def both_cribs(terms, crib, seat):
    """
    §9.8's fourth and fifth rungs: the show and the crib, whoever it belongs to.

    The two rungs differ by what the crib is assumed to fill with, which is `Discard`'s `opponent`
    and not this function -- a blind crib fills from the deck and a modelled one from the villain's
    own throws. Both are this objective.

    **Not `additive` minus the play**, quite: `additive` also carries the heels and the villain's
    show. Neither can change a ranking, since `rank` computes them before the fifteen candidates
    and hands every candidate the same value, so leaving them out changes no choice this rung
    makes -- it only keeps the objective a statement of what the choice actually sees.
    """
    return terms.hand + sign_of(seat) * np.asarray(crib, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Candidate:
    """One of the fifteen splits, priced, with the terms that priced it."""

    keep: tuple[int, ...]
    throw: tuple[int, ...]
    value: float
    terms: Terms
    #: the crib's mean under the basis, unsigned. Reported rather than re-derived by a reader
    crib: float

    def __repr__(self) -> str:
        return (f'<keep {self.keep} throw {self.throw}: {self.value:+.3f} '
                f'= hand {self.terms.hand:.2f} + play {self.terms.play:+.2f} '
                f'+ heels {self.terms.heels:+.2f} + crib {self.crib:.2f}>')


class Discard:
    """
    §5.4, executed: rank the fifteen splits of a six-card hand against a solved play.

    **It is handed a hand and nothing else.** No board, no opponent cards, and no knowledge of which
    objective is running -- the objective is `worth` and the board, when there is one, is inside it.
    §6.1's invariant applies to the discard exactly as it does to a served policy.
    """

    __slots__ = ('size', 'crib', 'pegging', 'shows', 'worth', 'villain', 'opponent', '_index')

    def __init__(self, size: Size, crib: Crib, pegging: Pegging, shows: Shows,
                 worth=additive, villain: float = 0.0, opponent=None):
        """
        `opponent` is the villain's throw-class distribution, or `None` for uniform.

        A parameter rather than a constant because producing it is a **fixed point** and not a fact
        about the deck: what the villain throws depends on the policy they are playing, which is the
        policy this object is helping define (§5.8). `bulk.throws_of` measures one from a sweep.
        """
        self.size = size
        self.crib = crib
        self.pegging = pegging
        self.shows = shows
        self.worth = worth
        self.villain = villain
        self.opponent = opponent
        self._index = shows.indexer()

    def _starters(self, held) -> list[int]:
        """The cards that could be cut, given the six the hero can see."""
        return [card for card in deck_of(self.size) if card not in held]

    def _hand_value(self, keep) -> float:
        """
        `E[show(k, starter)]`, read off §6.3's keep-class table rather than scored per starter.

        **This was 95% of a discard decision** -- fifteen keeps against every unseen starter, 83 ms
        at the standard size, which is 22 hours for the 962,988 hand classes of a single board. The
        table makes it a lookup, and §6.3's class is *exact* for what the show reads rather than a
        coarsening: all 270,725 holdings agree with their class, checked exhaustively.

        **The conditioning changes and §10.1 records what it costs.** The table's starter is uniform
        over the deck minus the keep; the exact value's is uniform over the deck minus all six the
        hero holds. `shows.drift` measures the gap at 0.052 points on average.
        """
        return self.shows.at(self._index(keep))

    def _heels(self, starters, seat: Seat) -> float:
        """The dealer's two for turning a jack, signed and weighted (§5.3's event 2)."""
        jacks = sum(1 for starter in starters if is_jack(starter, self.size))
        return sign_of(seat) * PER_HEELS * jacks / len(starters)

    def rank(self, held, seat: Seat) -> list[Candidate]:
        """
        Every split, best first. Ties keep the enumeration order, which `choose` then breaks.

        The sum over crib scores is written out rather than collapsed to the mean. Under `additive`
        the two are identical and a test says so; under §5.1's other objective they are not, and a
        discard that had quietly taken the mean would be maximizing the wrong thing without any
        change in shape to show for it.
        """
        held = tuple(held)
        if len(held) != self.size.dealt:
            raise ValueError(f'a discard is chosen from {self.size.dealt} cards, got {len(held)}')
        starters = self._starters(held)
        heels = self._heels(starters, seat)

        # **conditioned on all six cards, not on the two thrown.** The crib table is a joint over
        # both throws and `held` is what blocks the classes the villain cannot hold -- a seat
        # holding three fives leaves one in the deck, so a 5-5 against it is impossible. Done once
        # here rather than inside the loop because it reads only the hand (§10.1)
        self.crib.begin(held, self.opponent)
        spread = np.arange(self.crib.width)

        out = []
        for throw in combinations(held, self.size.thrown):
            keep = tuple(card for card in held if card not in throw)
            terms = Terms(hand=self._hand_value(keep),
                          play=self.pegging.value(keep, seat),
                          heels=heels,
                          villain=self.villain)
            row = self.crib.row(throw)
            value = float(row @ self.worth(terms, spread, seat))
            out.append(Candidate(keep, throw, value, terms, float(row @ spread)))

        out.sort(key=lambda candidate: -candidate.value)
        return out

    def choose(self, seat: Seat, held) -> tuple[int, ...]:
        """
        The throw. **This is the callable `rules.hand.play` takes as its `discard`.**

        Deterministic: the best candidate, and the enumeration order breaks a tie. A tie here is two
        splits of one hand with equal value, which is a genuine indifference rather than the
        `tail`'s case where the model has no opinion -- so there is nothing to average over.
        """
        return self.rank(held, seat)[0].throw

    def __repr__(self) -> str:
        return f'<Discard over {self.size.dealt} cards, {self.pegging!r}>'


def keeps_of(discard: Discard, deals, size: Size) -> np.ndarray:
    """
    The keep joint this policy induces, for feeding back into the next head (§5.8).

    `deals` yields `(pone six, dealer six)`. Each is discarded from at its own seat and the resulting
    keep classes are tallied **per seat**, then multiplied into a joint.

    **The product is an approximation and a new one** (§10.1). Two hands dealt from one deck are not
    independent -- a keep the pone holds is a keep the dealer cannot -- and the joint tally that
    would capture it is 1,820 x 1,820 cells against a sample that can only cover the two 1,820-wide
    marginals. Estimating what a sample cannot reach would be worse than naming what is assumed.

    A class never kept still gets a floor rather than a zero: the head solves a strategy at every
    node it builds, and a zero-prior keep is one whose strategy is then unconstrained -- which is
    fine until the next round's policy wants it and finds noise there.
    """
    classes = index_of_keep(size)
    counts = np.zeros((2, len(classes)), dtype=np.float64)
    for pone_six, dealer_six in deals:
        for slot, (seat, six) in enumerate(((Seat.PONE, pone_six), (Seat.DEALER, dealer_six))):
            throw = discard.choose(seat, six)
            keep = class_of([card for card in six if card not in throw], size)
            counts[slot, classes[keep]] += 1.0

    floor = 1.0 / len(classes)
    marginals = (counts + floor) / (counts + floor).sum(axis=1, keepdims=True)
    return np.outer(marginals[0], marginals[1])


@dataclass(frozen=True, slots=True)
class Check:
    """One candidate, priced both ways."""

    throw: tuple[int, ...]
    #: the crib's mean under the basis, conditioned on the throw alone
    factored: float
    #: the same expectation conditioned on all six cards the hero holds
    direct: float
    #: `V` under the basis, and `V` with the direct crib mean put in its place
    value: float
    corrected: float

    @property
    def error(self) -> float:
        """How much the factorization moves the crib term, signed."""
        return self.factored - self.direct


@dataclass(frozen=True, slots=True)
class Report:
    """What §10.1's factorization costs on one hand, measured rather than argued about."""

    checks: list[Check]
    #: whether correcting the crib term changes which split the policy would throw. **The number
    #: that matters**: an approximation that shifts every candidate together costs nothing, and one
    #: that reorders them costs a decision
    moved: bool

    @property
    def worst(self) -> float:
        """The largest crib-term error over the fifteen, unsigned."""
        return max(abs(check.error) for check in self.checks)

    @property
    def spread(self) -> float:
        """How far the top two candidates were apart -- what an error has to cross to reorder."""
        values = sorted((check.value for check in self.checks), reverse=True)
        return values[0] - values[1]

    def __repr__(self) -> str:
        return (f'<crib error at most {self.worst:.3f}, top two {self.spread:.3f} apart, '
                f'{"the pick moved" if self.moved else "the pick held"}>')


def report(discard: Discard, held, seat: Seat) -> Report:
    """
    Price §10.1's crib factorization against a direct evaluation. **M11's acceptance check.**

    **The direct one conditions on all six cards**, so the opponent's throw and the starter come from
    what the hero genuinely cannot see rather than from the deck minus two. That is the only
    difference between them, which is what makes the gap a measurement of the approximation rather
    than of two different calculations.

    Exact on both sides -- every starter and every opponent throw is enumerated -- so a difference
    here is the conditioning and never sampling noise. That is why this runs over a sample of *hands*
    and not a sample of outcomes: the noise belongs in which hands were looked at, where it can be
    quantified, not inside each answer where it cannot.

    The cost is `unseen x C(unseen - 1, thrown)` crib scorings per candidate, which is a few thousand
    at a mini size and 683,100 a hand at the standard one. A full-size run is a sampled study, not
    something to put in a loop.
    """
    size = discard.size
    held = tuple(held)
    unseen = [card for card in deck_of(size) if card not in held]

    checks = []
    for candidate in discard.rank(held, seat):
        tally: dict[int, int] = {}
        for crib, starter in cribs(unseen, candidate.throw, size):
            got = show.score(list(crib), starter, size, True)
            tally[got] = tally.get(got, 0) + 1

        # the whole distribution, not its mean: `worth` is only affine under `additive`, and a check
        # that assumed it was would stop measuring anything the moment M13 substitutes `W`
        count = sum(tally.values())
        direct = sum(got * n for got, n in tally.items()) / count
        corrected = sum(n / count * discard.worth(candidate.terms, got, seat)
                        for got, n in tally.items())
        checks.append(Check(candidate.throw, candidate.crib, direct,
                            candidate.value, float(corrected)))

    best = max(checks, key=lambda check: check.value)
    corrected = max(checks, key=lambda check: check.corrected)
    return Report(checks, best.throw != corrected.throw)

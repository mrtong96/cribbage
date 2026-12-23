"""
What one seat may legally see (DESIGN.md §6.1).

**The invariant: a policy handed one of these cannot reach the opponent's cards.** Not because it is
discouraged, but because the object holds no path to them -- only plain integers and tuples of them,
projected out of a solver state and cut loose from it. There is no live reference to the play, to the
deal, or to the state it came from, so there is nothing to reach *through*.

That mechanism is chosen because the failure it prevents does not look like a failure. §6.1 records
version_4 holding this as a convention a reviewer had to notice: a violation does not raise, does not
corrupt a game, and does not show up in any log -- it produces a stronger bot and a meaningless
measurement, which is the most expensive kind of bug this project can have.

**The opponent's card *count* is public and the cards are not**, which is why `opponent_cards` is an
`int` and is type-checked as one. A tuple of cards passed into that field would satisfy every other
check here, so it is refused explicitly.

**The crib is absent, and its absence is a rule rather than an oversight.** A seat knows the two
cards it threw -- `thrown` carries those -- but the crib is both seats' throws together, and neither
player sees the other's half until it is counted at §5.3's event 6. That includes the dealer, who
*owns* the crib and still has not seen it. So `thrown` is one seat's own half and there is no field
for the whole, which matters because the crib is the one place where the opponent's cards sit in a
container the acting seat has a legitimate interest in.

**Legality comes from the kernel, not from a rule restated here.** `legal` calls
`jit.play.playable`, the same primitive the solver walks, and that function takes a *single hand row*
-- so the invariant survives into compiled code, where a frozen dataclass cannot follow it (§6.5).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from version_5.src.jit import play as kernel
from version_5.src.jit.cards import value_of
from version_5.src.rules.seats import Seat, slot_of
from version_5.src.rules.size import Size


@dataclass(frozen=True, slots=True)
class PlayerState:
    """
    One seat's view of the play, as values rather than as references.

    Frozen, so a policy cannot reach back and alter the game it is being asked about; `slots`, so a
    policy cannot stash anything on it either.
    """

    #: whose view this is -- the seat being asked to act
    seat: Seat
    #: this seat's own cards, still in hand
    held: tuple[int, ...]
    #: **this seat's own** discards to the crib. Its own half only: see `crib` in the class notes
    thrown: tuple[int, ...]
    #: the starter, cut face up and public to both seats, or `None` before §5.3's event 1
    starter: int | None
    #: the public sequence: the **ranks** laid since the last reset, in order. Ranks rather than
    #: cards because §3.2 reads no suit during the play
    laid: tuple[int, ...]
    #: the cards laid in *earlier* series this hand. Public, and what constrains the opponent's hand
    gone: tuple[int, ...]
    #: the public running count
    total: int
    #: how many cards the opponent still holds. **A count, never the cards** (§6.1)
    opponent_cards: int
    #: the public board, by seat slot
    scores: tuple[int, ...]
    size: Size
    #: the whole public record of the play: `(seat slot, rank, the count it was laid onto)` per lay.
    #: **Public in the strictest sense** -- both seats watched every card go down -- and carried
    #: because a solved head keys on what *each* seat has laid, which `laid` and `gone` together
    #: cannot say. §6.1 exists because version_4's served head keyed on something its served form
    #: could not reconstruct; `window.locate` is what reconstructs it here.
    #:
    #: Defaulted empty because §5.3's event 0 has no play yet, not because a policy may skip it
    public: tuple[tuple[int, int, int], ...] = ()
    #: every **card** laid this hand, in order, across all series -- `public` with its suits.
    #:
    #: **Public in the same strict sense as the rest**: both seats watched every one of these go
    #: down, and `gone` already carries cards for the earlier series. This adds the current one, so
    #: the record is card-level throughout rather than card-level up to the last reset.
    #:
    #: Carried because a *review* needs it and a policy does not. §3.2 reads no suit during the
    #: play, so `public`'s ranks are what a solver keys on -- but the show counts the four cards a
    #: seat **kept**, including the ones it has already laid, so a rollout resuming this hand cannot
    #: reconstruct either seat's scoring hand from ranks alone (§12.6)
    played: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """
        The §6.1 invariant first, then the hygiene -- and **written flat because this is hot**.

        One of these is built per lay, so a rollout constructs tens of thousands of them: profiled
        at 13% of a sampled hand. The checks themselves are not the cost. Driving them from a loop
        over `(name, value)` pairs allocated a five-tuple of two-tuples on every construction, and
        `all(...)` built a generator per field; writing the same tests out costs **3x less** for
        identical semantics. Nothing is checked less than it was.
        """
        if isinstance(self.opponent_cards, bool) or not isinstance(self.opponent_cards, int):
            raise TypeError(
                f'opponent_cards is a count, not cards: got {self.opponent_cards!r}. §6.1 permits a '
                f'policy to know how many cards the opponent holds and not which.')
        for got in (self.held, self.thrown, self.laid, self.gone, self.scores):
            if not isinstance(got, tuple):
                raise TypeError(f'held, thrown, laid, gone and scores are tuples of plain ints; '
                                f'got {got!r}')
            for one in got:
                if not isinstance(one, int):
                    raise TypeError(f'a card, rank or score is a plain int; got {one!r} in {got!r}')
        if not isinstance(self.public, tuple):
            raise TypeError(f'public must be a tuple of (slot, rank, count) triples, '
                            f'got {self.public!r}')
        for row in self.public:
            if not isinstance(row, tuple) or len(row) != 3:
                raise TypeError(f'public must be a tuple of (slot, rank, count) triples, '
                                f'got {row!r}')
            for one in row:
                if not isinstance(one, int):
                    raise TypeError(f'public holds plain ints; got {one!r} in {row!r}')

    @property
    def owns_crib(self) -> bool:
        """Whether this seat's discards will be counted as its own (§5.3's event 6)."""
        return self.seat is Seat.DEALER

    @property
    def legal(self) -> tuple[int, ...]:
        """
        The cards this seat may lay onto the current count.

        Through `jit.play.playable`, which takes one hand row -- so what a policy is offered and what
        the solver enumerates are the same rule, computed by the same code (§6.5).
        """
        if not self.held:
            return ()
        held = np.array(self.held, dtype=np.int64)
        out = np.zeros(len(self.held), dtype=np.int64)
        count = kernel.playable(held, self.total, kernel.rules_of(self.size), out)
        return tuple(int(card) for card in out[:count])

    def would_award(self, card: int) -> tuple[int, str]:
        """
        What laying `card` would award this seat, **without laying it**: points and the reason.

        Through `jit.play.award_for` and `jit.play.limit_points`, which are the same primitives
        `lay` calls after it mutates -- so a policy pricing a candidate and the kernel scoring the
        real thing cannot drift (§6.5). Before these existed the only way to price a lay was to
        make it, which is why the heuristic rung ranked cards by rank and passed up fifteens.

        **The go is deliberately absent.** Whether a series closes on a go depends on whether the
        *opponent* can still play, which §6.1 does not let a policy ask. The limit is public and
        certain, so that half of the closing rule is here and the other half is not -- a policy
        wanting the go has to estimate it from `opponent_cards`, and calling that an estimate is
        the honest form.

        Returns `(0, '')` for a lay that scores nothing. Several awards collapse to their total
        with the highest-scoring reason named, because a policy ranks by points and a caller
        wanting the breakdown has `Play.lay`.
        """
        rules = kernel.rules_of(self.size)
        rank = card // self.size.suits
        total = self.total + value_of(rank, self.size.court)
        if total > self.size.limit:
            raise ValueError(f'{card} cannot be laid onto a count of {self.total}')
        series = np.zeros(2 * self.size.kept, dtype=np.int64)
        for at, one in enumerate(self.laid):
            series[at] = one
        series[len(self.laid)] = rank
        awards = np.zeros((kernel.MAX_AWARDS, 3), dtype=np.int64)
        got = kernel.award_for(series, len(self.laid) + 1, total, rank, rules, awards)

        points = int(awards[:got, kernel.POINTS].sum())
        reasons = [(int(awards[i, kernel.POINTS]), kernel.REASONS[int(awards[i, kernel.REASON])])
                   for i in range(got)]
        limit = kernel.limit_points(total, rules)
        if limit > 0:
            points += limit
            reasons.append((limit, kernel.REASONS[kernel.LIMIT_MADE]))
        if not reasons:
            return 0, ''
        return points, max(reasons)[1]

    def score(self, seat: Seat) -> int:
        """The public board for either seat. Scores are public; cards are not."""
        return self.scores[slot_of(seat)]

    @property
    def mine(self) -> int:
        return self.score(self.seat)

    @property
    def theirs(self) -> int:
        return self.score(self.seat.other)

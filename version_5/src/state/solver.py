"""
What a solver needs to define the subgame it is solving (DESIGN.md §6.1).

**One state, shared by every bot.** An earlier draft of §6.1 made this per-solver and subclassable,
on the theory that a random policy needs nothing and a discard solver needs less than a pegging
solver. That is true and it is not worth the cost: several state types mean several projections, and
a projection that exists twice is a projection that can disagree with itself -- which is the exact
failure §6.1 is written around, version_4's opening head keying on something its served form could
not reconstruct. Carrying a field a particular bot ignores costs nothing measurable. Narrowing by
subclass is available if a measurement ever says otherwise, and until then it is not a trade.

**Values, not references.** A solver state is a snapshot: it holds no `Play`, so it cannot observe
the game moving underneath it, and a caller that wants the state after a lay builds another. That is
cheap because it is per decision, not per kernel iteration -- the solver's inner loop works on arrays
lowered from this once, never on the object (§6.5).

**One state spans both decisions.** §5.3's discard happens before the cut, so `starter` is `None` and
there is no play yet; the pegging decisions come after, with all three filled in. Two constructors
name those two moments rather than two classes doing it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from version_5.src.rules.seats import SEAT_SLOTS, Seat
from version_5.src.rules.size import Size
from version_5.src.state.player import PlayerState


@dataclass(frozen=True, slots=True)
class SolverState:
    """
    The subgame, complete: both seats' holdings, both seats' discards, the board, the play so far.

    Everything a solver may legitimately see. The narrowing to what a *player* may see happens in
    `project` and nowhere else.
    """

    #: what each seat currently holds -- six each before the discard, dwindling through the play
    held: dict[Seat, tuple[int, ...]]
    scores: dict[Seat, int]
    size: Size
    #: what each seat threw. Both halves; a projection takes one
    thrown: dict[Seat, tuple[int, ...]] = field(default_factory=dict)
    #: the cut, or `None` before §5.3's event 1
    starter: int | None = None
    #: the ranks laid in the current series, and the cards laid in earlier ones
    laid: tuple[int, ...] = ()
    gone: tuple[int, ...] = ()
    #: the public record of the play, `(seat slot, rank, count laid onto)` per lay. Public, so it
    #: passes through `project` untouched -- see `PlayerState.public`
    public: tuple[tuple[int, int, int], ...] = ()
    #: the same record with its suits -- see `PlayerState.played`. Public for the same reason, and
    #: carried because a review has to resume this hand and the show counts cards a seat has
    #: already laid (§12.6)
    played: tuple[int, ...] = ()
    total: int = 0
    #: who acts next, where that is defined
    turn: Seat | None = None

    @classmethod
    def at_discard(cls, held: dict[Seat, tuple[int, ...]], scores: dict[Seat, int],
                   size: Size) -> SolverState:
        """§5.3's event 0: six cards each, nothing thrown, no cut, no play."""
        return cls(held=dict(held), scores=dict(scores), size=size)

    @classmethod
    def at_play(cls, play, scores: dict[Seat, int], starter: int,
                thrown: dict[Seat, tuple[int, ...]]) -> SolverState:
        """§5.3's event 3, snapshotted: whatever the play holds right now, as values."""
        return cls(
            held={seat: play.hand(seat) for seat in SEAT_SLOTS},
            scores=dict(scores),
            size=play.size,
            thrown=dict(thrown),
            starter=int(starter),
            laid=play.laid,
            gone=play.gone,
            public=play.public,
            played=play.played,
            total=play.total,
            turn=play.turn,
        )

    def project(self, seat: Seat) -> PlayerState:
        """
        One seat's view, as values cut loose from this object.

        Note what happens to the opponent's hand: `len` of it and nothing else. That single call is
        the whole of what a policy learns about the cards it may not see, and it is deliberately the
        only place in the codebase where a projection touches the other seat's holding.

        `thrown[seat]` for the same reason -- this seat's own half of the crib, indexed by the seat
        being projected, so asking for one view cannot return the other's discards.
        """
        return PlayerState(
            seat=seat,
            held=tuple(int(card) for card in self.held[seat]),
            thrown=tuple(int(card) for card in self.thrown.get(seat, ())),
            starter=self.starter,
            laid=self.laid,
            gone=self.gone,
            public=self.public,
            played=self.played,
            total=self.total,
            opponent_cards=len(self.held[seat.other]),
            scores=tuple(int(self.scores[s]) for s in SEAT_SLOTS),
            size=self.size,
        )

    def asked(self) -> PlayerState:
        """The view of whoever is to act, which is what a driver wants nine times in ten."""
        if self.turn is None:
            raise ValueError('no seat is to act in this state, so there is no view to project')
        return self.project(self.turn)

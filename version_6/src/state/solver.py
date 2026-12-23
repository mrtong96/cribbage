"""
What a solver needs to define the subgame it is solving (DESIGN.md §6.1).

**One state, shared by every bot.** Several state types mean several projections, and a projection
that exists twice can disagree with itself -- which is the failure §6.1 is written around. Carrying
a field a particular bot ignores costs nothing measurable, so narrowing by subclass is held back
until a measurement asks for it.

**The derivation runs one way.** A `PlayerState` is *projected* from one of these, never assembled
beside it, so there is one statement of what a seat may see rather than one per caller.
"""
from dataclasses import dataclass, field

from version_6.src.jit import play as kernel
from version_6.src.rules.play import Play
from version_6.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_6.src.rules.size import Size
from version_6.src.state.player import PlayerState


@dataclass(frozen=True, slots=True)
class SolverState:
    """The subgame a solver is solving: both hands, the public record, and the board."""

    size: Size
    #: what each seat kept, by seat slot
    kept: tuple
    #: what each seat threw, by seat slot
    thrown: tuple = ((), ())
    starter: int | None = None
    #: what each seat still holds, by seat slot. Equal to `kept` before a card is laid
    held: tuple = None
    #: the ranks laid since the last reset
    laid: tuple = ()
    #: every card laid this hand, in order
    gone: tuple = ()
    total: int = 0
    #: whose turn it is
    turn: Seat = Seat.PONE
    #: per seat slot, the largest card value that seat is proven not to hold. `(0, 0)` at the lead,
    #: raised by every decline, and **never reset** -- a proof obtained at a high count survives the
    #: series that produced it, because cards do not reappear
    floors: tuple = (0, 0)
    board: tuple = (0, 0)
    public: tuple = ()

    def __post_init__(self) -> None:
        if self.held is None:
            object.__setattr__(self, 'held', self.kept)

    @classmethod
    def at_discard(cls, size: Size, pone, dealer, board=(0, 0)) -> 'SolverState':
        """The state before either seat has thrown. `kept` is the whole dealt hand here."""
        return cls(size=size, kept=(tuple(pone), tuple(dealer)), board=tuple(board))

    @classmethod
    def at_play(cls, size: Size, pone, dealer, starter, thrown=((), ()),
                board=(0, 0)) -> 'SolverState':
        """The state at the opening lead, with the keeps fixed and the starter cut."""
        return cls(size=size, kept=(tuple(pone), tuple(dealer)), thrown=tuple(thrown),
                   starter=starter, board=tuple(board))

    @classmethod
    def of(cls, play: Play, kept, thrown, starter, board=(0, 0)) -> 'SolverState':
        """
        The state a live `Play` is in. The one place a solver state is read off the observer level.

        §6.1 puts the observer level at `rules.hand.Hand` rather than in a type of its own, so this
        is where the three levels meet: a `Play` in, a `SolverState` out, and `project` from there.
        """
        return cls(size=play.size, kept=tuple(tuple(one) for one in kept),
                   thrown=tuple(tuple(one) for one in thrown), starter=starter,
                   held=tuple(play.held(seat) for seat in SEAT_SLOTS),
                   laid=play.laid, gone=play.played, total=play.total, turn=play.turn,
                   floors=play.floors, board=tuple(board), public=play.public)

    def project(self, seat: Seat) -> PlayerState:
        """
        `seat`'s view of this state. **The only place a player state is built.**

        Cut loose rather than wrapped: what comes back holds integers and tuples, with no reference
        to this object, so no amount of attribute access from a policy reaches the opponent. The
        opponent's holding crosses as a **count**, which is public because it follows from what has
        been laid.

        **Both floors cross over**, unprojected. They are public, and what they say about the
        opponent is a proof drawn from what everyone watched rather than a look at their cards.
        """
        mine, theirs = slot_of(seat), slot_of(seat.other)
        return PlayerState(
            size=self.size, seat=seat,
            kept=tuple(self.kept[mine]), held=tuple(self.held[mine]),
            thrown=tuple(self.thrown[mine]), starter=self.starter,
            laid=tuple(self.laid), gone=tuple(self.gone), total=self.total,
            opponent_cards=len(self.held[theirs]), floors=tuple(self.floors),
            scores=tuple(self.board), public=tuple(self.public))

    def asked(self, seat: Seat) -> tuple:
        """
        What `seat` is being asked to choose between here.

        Before the starter, the throws it could make; after it, the cards it may lay. One method
        because a bot is asked one question at a time and the state knows which it is.
        """
        if self.starter is None:
            from itertools import combinations
            return tuple(combinations(sorted(self.kept[slot_of(seat)]), self.size.thrown))
        return self.project(seat).legal()

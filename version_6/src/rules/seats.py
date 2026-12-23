"""
Who is who, and the one orientation values are kept in (DESIGN.md §4.2, §4.6).

**Values are the pone's differential throughout.** The pone maximizes and the dealer minimizes one
number, so no sign convention has to be remembered per call site. `Seat.other` is the only place the
two are related.

The slot order is the kernels' order: a kernel holds seats as array indices, and `SEAT_SLOTS` is the
single statement of which index is which.

**A seat is a role and a player is a person.** A `Seat` alternates every hand while the `Player`
holding it does not, and `seating` is the one place the two meet. Using a seat where the dealing
role was meant hands the crib, the second count and the lead to the same side every hand, and
version_3 showed how quietly that fails: the rules are untouched, every card is accounted for, the
deal visibly alternates, hands score plausibly, and it surfaced only as two *identical* bots
finishing 126-65. The standing check is §4.6's symmetry control, because identical players with the
first deal alternating have to pool to exactly one half.

**Only a `Seat` has a slot.** A kernel holds seats as array positions and never sees a person, so
`Seat` carries integers and `Player` carries names. A player that cannot be mistaken for an index
cannot be used as one.
"""
import enum


class _Pair(enum.Enum):
    """
    What the two-valued axes share: exactly two members, and `other` as the only way to flip.

    A flip is one idea, so it is written once (§6.5) rather than per axis. Neither axis is an
    index and `enum.Enum` already refuses to be one, which is why nothing here has to say so.
    """

    @property
    def other(self):
        """The opposing member."""
        first, second = type(self)
        return second if self is first else first

    def __repr__(self) -> str:
        return self.name


class Seat(_Pair):
    """Which side of the deal a player is on this hand."""

    PONE = 0
    DEALER = 1

    @property
    def slot(self) -> int:
        """This seat's index in the kernels' arrays."""
        return self.value


class Player(_Pair):
    """
    Which person is at the table. Fixed for a whole game, while their `Seat` alternates every hand.

    Named rather than numbered: a person is never an array position, and the names are what makes
    a slot that should have been a seat fail loudly instead of indexing something.
    """

    FIRST = 'first'
    SECOND = 'second'


#: index order for the kernels, which hold seats as slots rather than as objects
SEAT_SLOTS = (Seat.PONE, Seat.DEALER)


#: the slots by name, so a layer above can index an array without restating `0` and `1`. §6.5
#: applies to a one-liner as much as to a rule: `model/` had this twice before the linter said so
PONE, DEALER = Seat.PONE.value, Seat.DEALER.value


def slot_of(seat: Seat) -> int:
    """The kernel slot for `seat`."""
    return seat.value


def seat_at(slot: int) -> Seat:
    """The seat a kernel slot names. The inverse of `slot_of`."""
    return SEAT_SLOTS[slot]


#: both people, in the order a matchup names them. Deliberately not a slot order -- only a seat has
#: one -- so this says who is first and nothing about where anything is stored
PLAYERS = (Player.FIRST, Player.SECOND)


def seating(dealer: Player) -> dict:
    """
    Who holds which role this hand, as `{Seat: Player}`. The one place the two axes meet.

    A function rather than an expression at each call site, so the mapping can be tested on its own
    and anyone asking how a person becomes a seat finds exactly one answer.
    """
    return {Seat.DEALER: dealer, Seat.PONE: dealer.other}

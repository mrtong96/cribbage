"""
The seat vocabulary, defined once.

Seats index the second axis of `peg_ev` and `keep_dist`, the first axis of the discard policy,
and the score list of a `PeggingHand`. `core/pegging.py` and `stage1_discard/solver.py` used to
declare these separately; if the two ever disagreed, `peg_ev` would be indexed backwards and
nothing would fail loudly. So there is one definition and everything imports it.
"""
from dataclasses import dataclass

NON_DEALER = 0
DEALER = 1

SEATS = (NON_DEALER, DEALER)
SEAT_NAMES = {NON_DEALER: 'non-dealer', DEALER: 'dealer'}


def other(seat: int) -> int:
    """The opponent of `seat`."""
    return 1 - seat


@dataclass(frozen=True)
class Roles:
    """
    Which seat holds which role for one hand.

    `DEALER` and `NON_DEALER` do double duty in this codebase: they name a **seat** (which of the
    two players) and they name a **role** (who is dealing this hand). Both are the same two ints,
    so nothing stops one being used where the other was meant, and the failure is always silent —
    the rules engine is untouched, every card is accounted for, and hands score plausibly.

    That mistake has now been made five times: the crib went to a fixed seat every hand; the
    ladder's contender dealt in both orientations; it dealt first in every game; a replay printed
    one player's six beside the other's kept cards; and every review was tagged by role, so
    "this player's mistakes" quietly returned both players' moves in one role.

    Every one of those was a hand-written translation. This is the translation, written once:
    construct it with the seat that is dealing and ask it, rather than doing arithmetic on the
    constants at the call site.
    """
    dealer: int

    @property
    def pone(self) -> int:
        """The seat not dealing this hand."""
        return other(self.dealer)

    def seat_of(self, role: int) -> int:
        """Which seat is playing `role` this hand."""
        return self.dealer if role == DEALER else self.pone

    def role_of(self, seat: int) -> int:
        """Which role `seat` holds this hand."""
        return DEALER if seat == self.dealer else NON_DEALER

    def by_role(self, by_seat) -> dict:
        """Re-index anything indexed by seat so it is indexed by role."""
        return {self.role_of(seat): by_seat[seat] for seat in SEATS}

    def by_seat(self, by_role) -> dict:
        """Re-index anything indexed by role so it is indexed by seat."""
        return {self.seat_of(role): by_role[role] for role in SEATS}

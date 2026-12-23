"""
The game's dimensions, as a value rather than as constants (DESIGN.md §3.1).

version_4 hard-coded thirteen ranks and four suits, and then built a second package holding a
smaller game so that solvers could be checked against exhaustive answers -- which meant **the thing
being tested was never the thing that ships** (§7.2). Here the dimensions are a parameter and the
small game is the same code at a smaller setting.

**Everything downstream takes a `Size` and nothing reads a module-level constant**, because a
constant is what makes a parameter impossible later. §6.6 records that this runs through every
kernel signature, which is why it is settled here in M0 rather than retrofitted.

Two dimensions are *not* free, and §3.1 flags them:

  * `fifteen` and `limit` (15 and 31) belong to the rules rather than to the deck. They stay
    parameters because a small game may want different ones, but they default to the real values,
    and the standard game is not "a setting" of them -- it is the game.
  * `jack` names the rank that scores his nobs, and a deck too small to contain one sets it to
    `None`. That is not a rule change: it is the rule applying vacuously. The alternative -- nobs
    silently scoring on whatever rank happens to sit at index ten of a five-rank deck -- is exactly
    the rank-and-suit confusion §3.3 exists to prevent.
"""
from __future__ import annotations

from dataclasses import dataclass

from version_5.src.jit.cards import value_of


@dataclass(frozen=True, slots=True)
class Size:
    """
    One game's dimensions. Immutable, hashable, and carried explicitly.

    Frozen so that it can key a cache and so that no solver can adjust the game underneath another.
    Hashable for the reason artifacts carry a digest (§6.7): a table built for one `Size` is
    meaningless against another, and the cheapest way to say so is to store the size beside it.
    """

    ranks: int = 13
    suits: int = 4
    dealt: int = 6
    kept: int = 4
    target: int = 121
    #: the count that scores, and the count that may never be exceeded (§3.2)
    fifteen: int = 15
    limit: int = 31
    #: the largest a single card contributes to the count, so `J`, `Q` and `K` all count ten
    court: int = 10
    #: the rank scoring his nobs, or `None` where the deck has no such rank
    jack: int | None = 10

    def __post_init__(self) -> None:
        if self.ranks < 1 or self.suits < 1:
            raise ValueError(f'a deck needs at least one rank and one suit, got {self}')
        if not 0 < self.kept < self.dealt:
            raise ValueError(f'must keep fewer than dealt and more than none, got {self}')
        if self.deck < 2 * self.dealt + 1:
            raise ValueError(
                f'{self.deck} cards cannot deal {self.dealt} to each of two players and a starter')
        if self.jack is not None and not 0 <= self.jack < self.ranks:
            raise ValueError(f'jack {self.jack} is not a rank of a {self.ranks}-rank deck')
        if self.target < 1:
            raise ValueError(f'target {self.target} is not a score to play to')
        if self.limit < self.fifteen:
            raise ValueError(f'count limit {self.limit} is below the scoring count {self.fifteen}')

    @property
    def deck(self) -> int:
        """How many distinct cards exist."""
        return self.ranks * self.suits

    @property
    def thrown(self) -> int:
        """How many cards each player discards to the crib."""
        return self.dealt - self.kept

    @property
    def crib(self) -> int:
        """How many cards the crib holds, from both players together."""
        return 2 * self.thrown

    @property
    def shown(self) -> int:
        """How many cards are counted at a show: what was kept, plus the starter (§3.3)."""
        return self.kept + 1

    @property
    def unseen(self) -> int:
        """
        Cards one player cannot see when the starter is cut.

        What his heels is conditioned on (§3.5): a player knows their own `dealt`, so the starter is
        uniform over the rest. That is why the two players compute different values for the same
        physical event and both are right.
        """
        return self.deck - self.dealt

    def value(self, rank: int) -> int:
        """
        What a rank contributes to the running count -- **not** its position for pairs and runs.

        The single most quietly dangerous thing in the rules is that a card has two numeric meanings
        and they disagree for exactly the court ranks. Anything storing one integer per card gets
        one of the two facts wrong, so the two live behind separately named accessors (§3.1). This
        one is the count; the rank index itself is the other.

        Delegates to `jit/cards.py` rather than restating `min(rank + 1, court)`. A rule short
        enough to retype is a rule short enough to retype *differently*, and §6.5 does not make an
        exception for one-liners -- version_4 had this rule twice.
        """
        return int(value_of(rank, self.court))


#: the real game
STANDARD = Size()

#: small enough to solve exhaustively, and the *same code* (§7.2). Five ranks means the deck has no
#: jack, so nobs applies vacuously rather than being switched off by a flag somewhere else.
#:
#: **It cannot reach a go, and that is a hole rather than a property.** The largest card is worth
#: five, so four lays reach twenty against a limit of thirty-one and no seat is ever stranded: the
#: window it builds has *zero* `pass_to` or `reset_to` edges and zero leaves where a holding cannot
#: act. Every rule about being stuck -- the pass, the go, the reset, and the order they are awarded
#: in -- is therefore exempt from any check that runs only here. §7.4 records the cost: a
#: mis-ordered go in the resumed continuation survived every mini test and every standard-size
#: check that filtered those positions out, and was worth 0.13 of win probability at the corner.
#: Use `NARROW` alongside it wherever the play's ordering is what is being tested.
MINI = Size(ranks=5, jack=None)

#: **The smallest hand that is still a hand**, for tests whose claims are about the sweep rather
#: than about cribbage: the visiting order, which cells one solve writes, what a partial surface
#: says it holds, what the stopping rule reports.
#:
#: Keeping two of four is the whole of it. The board loop's cost is not the CFR solve but building
#: the boundary, which enumerates a seat's keeps against its opponent's -- so it falls with the
#: *hand* and is untouched by fewer rounds or fewer iterations. Shrinking the target instead buys
#: nothing: the lattice is an array, and a sweep of the top diagonals solves the same few boards
#: whatever the target is. §7.2 has the measurement.
#:
#: **Not a game to measure anything in.** Two-card keeps cannot make a run or a double pair royal,
#: and like `MINI` the deck cannot reach a go. Anything numeric belongs at `MINI` or above, and
#: anything about the play's ordering belongs at `NARROW`.
TINY = Size(ranks=5, suits=4, dealt=4, kept=2, jack=None)

#: **Thirteen ranks so the count can pass `limit - court` and the go fires; two suits so the deck
#: stays small.** The window depends on the ranks and the count and not on the suits, so this builds
#: the *same* 42,545-node tree the standard game does -- 18,552 of its leaves have a holding that
#: cannot act -- while the hand classes fall from 962,988 to 115,258, which is where the solving
#: cost lives. It is the small game for anything about the play's order (§7.2).
NARROW = Size(ranks=13, suits=2, dealt=6, kept=4, target=121)

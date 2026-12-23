"""
The game's dimensions, as a value rather than as constants (DESIGN.md §3.1).

**Everything downstream takes a `Size` and nothing reads a module-level constant**, because a
constant is what makes a parameter impossible later. It runs through every kernel signature, which
is why it is settled in M0 rather than retrofitted.

The reduced sizes are the *same code* at a smaller setting, not a second package holding a smaller
game -- which is what makes an exhaustive check a check of the thing that ships.

Two dimensions are not free:

  * `fifteen` and `limit` belong to the rules rather than to the deck. They stay parameters because
    a small game may want different ones, but the standard game is not "a setting" of them.
  * `jack` names the rank that scores his nobs, and a deck too small to contain one sets it to
    `None`. That is the rule applying vacuously, not a rule change -- the alternative is nobs
    scoring on whatever rank happens to sit at index ten of a five-rank deck.
"""
import functools
from dataclasses import dataclass

from version_6.src.jit.cards import value_of


@functools.lru_cache(maxsize=32)
def _values(ranks: int, court: int) -> tuple:
    """
    What every rank of this deck adds to the count, built once per deck shape.

    Keyed on the two fields the answer depends on rather than on the `Size`, so sizes differing
    only in their target or their jack share one table. The entries come from `value_of`, which
    stays the only statement of the rule.
    """
    return tuple(int(value_of(rank, court)) for rank in range(ranks))


@dataclass(frozen=True, slots=True)
class Size:
    """
    One game's dimensions. Immutable, hashable, and carried explicitly.

    Frozen so it can key a cache and so no solver can adjust the game underneath another. A table
    built for one `Size` is meaningless against another, and storing the size beside it is the
    cheapest way to say so.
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

        A player knows their own `dealt`, so the starter is uniform over the rest -- which is why
        the two players compute different values for the same physical event and both are right.
        """
        return self.deck - self.dealt

    @property
    def biggest(self) -> int:
        """
        The largest value a single card can contribute, which is `court` or the top rank.

        **Not `court`.** A seat is stuck only when no card it *holds* fits, so the threshold for a
        go is the largest value the deck actually contains. The two agree at the standard size and
        differ wherever the deck has fewer ranks than the court, which is where a check written
        against `court` passes at full size and fails silently at the reduced ones (§4.4a).
        """
        return self.value(self.ranks - 1)

    def value(self, rank: int) -> int:
        """
        What a rank contributes to the running count -- **not** its position for pairs and runs.

        Still `jit/cards.py`'s rule and not a restatement of it; what is cached is the answer for
        every rank of this deck, built once by `_values` below. A rule short enough to retype is a
        rule short enough to retype differently, and §6.5 makes no exception for one-liners:
        version_4 had this rule twice.

        **A rank outside the deck raises** rather than returning the number `value_of` happens to
        give for it. There is no such card, so every answer is wrong and the loud one is better.
        """
        if not 0 <= rank < self.ranks:
            raise ValueError(f'{rank} is not a rank of a {self.ranks}-rank deck')
        return _values(self.ranks, self.court)[rank]


#: the real game
STANDARD = Size()

#: small enough to solve exhaustively, and the *same code*. Five ranks means the deck has no jack,
#: so nobs applies vacuously rather than being switched off by a flag somewhere else.
#:
#: **It cannot reach a go, and that is a hole rather than a property.** The largest card is worth
#: five, so four lays reach twenty against a limit of thirty-one and no seat is ever stranded. Every
#: rule about being stuck -- the pass, the go, the reset, the order they are awarded in, and §4.4a's
#: floors -- is exempt from any check that runs only here. Use `NARROW` alongside it wherever the
#: play's ordering is what is being tested.
MINI = Size(ranks=5, jack=None)

#: **The smallest hand that is still a hand**, for tests whose claims are about the sweep rather
#: than about cribbage. Two-card keeps cannot make a run, and like `MINI` the deck cannot reach a
#: go, so nothing numeric belongs here.
TINY = Size(ranks=5, suits=4, dealt=4, kept=2, jack=None)

#: **Thirteen ranks so the count can pass `limit - biggest` and the go fires; two suits so the deck
#: stays small.** The window depends on the ranks and the count and not on the suits, so this builds
#: the same tree the standard game does while the hand classes fall by an order of magnitude. It is
#: the small game for anything about the play's order, and the only reduced size where §4.4a's
#: floors are reachable at all.
NARROW = Size(ranks=13, suits=2, dealt=6, kept=4, target=121)

#: **The go made dense, and small enough to check exhaustively.** `NARROW` can reach a go but builds
#: the standard game's window, which is far too large to enumerate every pair of holdings against;
#: `MINI` is small enough and cannot reach one at all. Lowering the limit closes that gap: a seat is
#: stuck above a count of six, so a tenth of the window's nodes carry a go edge and the whole thing
#: is 3,745 nodes over 126 classes.
#:
#: It is the only reduced size where a claim about the go, the reset, or §4.4a's floors can be
#: checked against *every* holding rather than against a sample. `fifteen` and `limit` move together
#: because the rules require the scoring count to be reachable, and nothing here scores -- use
#: `NARROW` for anything numeric.
CRAMPED = Size(ranks=6, suits=3, dealt=6, kept=4, fifteen=8, limit=12, jack=None)

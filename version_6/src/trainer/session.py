"""
A finished game, replayed and priced (DESIGN.md §4.6b item 5; version_5 §12.7, §12.8).

**Post-game review is the product.** What a learner uses is a finished game with every decision
priced, so this reads a `GameRecord` rather than sitting inside a live driver -- which is what makes
any reviewed hand reproducible from the file alone, and lets a profile re-price old games under a
newer field instead of keeping verdicts that rot (version_5 §13.7).

**The positions are the record's, read by `game/log.positions`**, which builds each hand the way
`replay` does and stops at each decision. A review therefore prices the position that occurred,
projected as the driver projected it, and the decisions are history: nothing here plays.

**Forced lays are counted and never priced**, as in `Reviewing`: one legal card is not a decision.
A lay the advisor declines -- an opponent its belief cannot describe -- is counted as unpriced, so
a summary never implies a decision was reviewed when it was not.

**The worst decisions are ranked by kind, then by size against their unit's blunder line**:
blunders before mistakes, and inside one kind a cost in points and one in win probability are
ordered by how far each is past its own unit's edge -- the only scale the two share.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from version_6.src.game import log
from version_6.src.trainer.review import BLUNDER_AT, SEVERITIES, tally, totals


@dataclass(frozen=True, slots=True)
class Decision:
    """One decision of the game: whose, in which hand, and its review or why there is none."""

    hand: int
    player: object
    kind: str
    review: object = None
    forced: bool = False

    @property
    def priced(self) -> bool:
        return self.review is not None


@dataclass
class Session:
    """A reviewed game: the record, and one `Decision` per decision in it, in order."""

    record: object
    decisions: list = field(default_factory=list)

    def of(self, player=None) -> list:
        """The decisions one player made, or all of them."""
        return [one for one in self.decisions if player is None or one.player is player]

    def reviews(self, player=None) -> list:
        return [one.review for one in self.of(player) if one.priced]

    def totals(self, player=None) -> tuple:
        """`(win, points, reached)` over every priced decision, as `review.totals` reads them."""
        return totals(self.reviews(player))

    def worst(self, player=None, most: int = 5) -> list:
        """The mistakes and blunders, worst first."""
        return worst(self.reviews(player), most)

    def summary(self, player=None) -> str:
        """
        One line: what was given up over what was shown, and what could not be priced or was
        forced, so the coverage of every number is on the same line as the number.
        """
        mine = self.of(player)
        line = tally(self.reviews(player), len({one.hand for one in mine}) or None)
        unpriced = sum(1 for one in mine if not one.priced and not one.forced)
        forced = sum(1 for one in mine if one.forced)
        if unpriced:
            line += f'; {unpriced} not priced'
        if forced:
            line += f'; {forced} forced'
        return line


def worst(reviews, most: int = 5) -> list:
    """
    The mistakes and blunders, worst first: by kind, then by size against the unit's blunder
    line. One rule for a replayed session and a live one, so the two cannot rank a game
    differently.
    """
    got = [one for one in reviews if one.shown]
    got.sort(key=lambda one: (SEVERITIES.index(one.severity),
                              -one.given_up() / BLUNDER_AT[one.unit]))
    return got[:most]


def review_game(record, advisor, players=None) -> Session:
    """
    Price every decision in `record` with `advisor`, for `players` or for both.

    Positions are read in the order they were played, so a session lists the game as it went.
    """
    session = Session(record)
    for at in log.positions(record):
        if players is not None and at.player not in players:
            continue
        kind = 'discard' if at.seen.starter is None else 'lay'
        if kind == 'lay' and len(at.seen.legal()) == 1:
            session.decisions.append(Decision(at.hand, at.player, kind, forced=True))
            continue
        session.decisions.append(Decision(at.hand, at.player, kind,
                                          advisor.review(at.seen, at.chosen)))
    return session

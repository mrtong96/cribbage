"""
§13.3's EV drill: hands from nil-nil, and no game (DESIGN.md §13.3, §5.2).

The board-aware trainer teaches position (§12.2); this teaches the other half, and to do that it
has to **remove** the board rather than ignore it. So a drill deals, discards, plays, counts and
deals again -- and never finishes a game.

That is not a simplification of the full mode, it is what the objective already is. The EV model
does not read the board (§5.2), so every hand from nil-nil is the same problem: each is directly
comparable to the last, and "you gave up 0.3 points" means the same thing on hand one and hand two
hundred. A running score would invite the learner to reason about a position the advice behind it
is blind to, which is the gap §12.5's second caveat exists to disclose -- the drill closes it by
construction instead.

**No driver, because there is no game.** `game.driver` owns the sequence of hands and the moment
one of them ends the contest (§3.4); a drill has neither. It runs `rules.hand.play` directly, which
is the same call the driver makes and the same call `bot.audit` and §9.6's award histogram already
use in bulk -- so the rules are reached by one path here as everywhere else (§13.1).

**The role alternates even though the score does not.** Dealing and being dealt to are different
problems -- the crib, the lead and the order of the count all move -- so a drill that pinned the
person to one seat would drill half the game. `rotate=False` pins it deliberately, which is what
somebody working on their crib wants; alternating is the default because it is the whole game.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from version_5.src.jit import dealing
from version_5.src.rules import hand as rules_hand
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat, seating
from version_5.src.rules.size import STANDARD, Size
from version_5.src.trainer.review import Reviewing, given_up

#: the board every drill hand is played from, and the only one (§5.2)
NIL = {Seat.PONE: 0, Seat.DEALER: 0}


@dataclass(frozen=True, slots=True)
class Round:
    """One drilled hand: who dealt it, what it scored, and what each decision cost."""

    index: int
    dealer: Player
    deal: rules_hand.Deal
    result: rules_hand.Hand
    #: `Player -> the reviews that player produced this hand`
    reviews: dict = field(default_factory=dict)

    def points(self, who: Player) -> int:
        """What this person scored, by the role they held. §4.3's join, in one place."""
        seats = seating(self.dealer)
        for seat in SEAT_SLOTS:
            if seats[seat] is who:
                return int(self.result.scores[seat])
        raise KeyError(who)

    @property
    def mistakes(self) -> dict:
        return {who: tuple(one for one in got if one.reportable())
                for who, got in self.reviews.items()}

    def __repr__(self) -> str:
        priced = sum(len(one) for one in self.reviews.values())
        return (f'<drill hand {self.index}, dealt by {self.dealer.name}: '
                f'{self.result.scores[Seat.PONE]}-{self.result.scores[Seat.DEALER]}, '
                f'{priced} priced>')


class Drill:
    """
    Hands from nil-nil, with every decision reviewed.

    `advisor_for(board, dealer)` takes the same signature the full session does, so one advisor
    factory configures both -- it is simply always called with the nil board here. `watching` names
    the player being reviewed, or `None` for both.

    `first_dealer` deals the first hand and `rotate` says whether the deal moves after it. Pinned,
    every hand drills one role; alternating, they come in pairs.
    """

    def __init__(self, players: dict, size: Size = STANDARD, advisor_for=None,
                 seed: int | None = None, watching: Player | None = None,
                 first_dealer: Player = Player.FIRST, on_round=None, names: dict | None = None,
                 rotate: bool = True, on_lay=None, on_throw=None):
        self.players = dict(players)
        self.names = dict(names) if names else {}
        self.size = size
        self.advisor_for = advisor_for
        self.watching = watching
        self.on_round = on_round
        self.first_dealer = first_dealer
        self.rotate = rotate
        self.on_lay = on_lay
        self.on_throw = on_throw
        self.rounds: list[Round] = []
        #: decisions an advisor declined to price, accumulated as the wrappers are discarded
        self.unpriced = 0
        if seed is not None:
            dealing.seed(seed)
        self._deck = dealing.fresh(size)
        self._into = self._scratch(size)

    @staticmethod
    def _scratch(size: Size):
        import numpy as np

        return np.zeros((2, size.dealt), dtype=np.int64)

    def _seat(self, dealer: Player) -> dict:
        """One reviewing wrapper per watched person, rebuilt per hand so reviews split cleanly."""
        advisor = None if self.advisor_for is None else self.advisor_for((0, 0), dealer)
        out = {}
        for who, player in self.players.items():
            base = player
            if self.on_lay is not None or self.on_throw is not None:
                from version_5.src.gui.session import Observing

                base = Observing(player, who, self.on_lay, self.on_throw)
            watched = advisor is not None and (self.watching is None or who is self.watching)
            out[who] = Reviewing(base, advisor) if watched else base
        return out

    def dealer_of(self, index: int) -> Player:
        """Who deals hand `index`. One place, so the renderer can say so *before* the hand."""
        if not self.rotate:
            return self.first_dealer
        return self.first_dealer if index % 2 == 0 else self.first_dealer.other

    def role_of(self, who: Player, index: int = None) -> Seat:
        """Which role `who` holds in hand `index`, defaulting to the one about to be dealt."""
        index = len(self.rounds) if index is None else index
        return Seat.DEALER if self.dealer_of(index) is who else Seat.PONE

    def once(self) -> Round:
        """Deal one hand, play it to the count, and price it. The board never moves."""
        index = len(self.rounds)
        dealer = self.dealer_of(index)
        seats = seating(dealer)
        asked = self._seat(dealer)

        deal = rules_hand.deal(self.size, self._deck, self._into)
        result = rules_hand.play(
            deal, NIL, self.size,
            lambda state: asked[seats[state.seat]].discard(state),
            lambda state: asked[seats[state.seat]].choose(state))

        reviews = {who: tuple(one.reviews) for who, one in asked.items()
                   if isinstance(one, Reviewing)}
        self.unpriced += sum(one.unpriced for one in asked.values()
                             if isinstance(one, Reviewing))
        got = Round(index, dealer, deal, result, reviews)
        self.rounds.append(got)
        if self.on_round is not None:
            self.on_round(got)
        return got

    def run(self, hands: int) -> list:
        for _ in range(hands):
            self.once()
        return self.rounds

    # --- what a renderer asks for ----------------------------------------------------------

    @property
    def reviews(self) -> list:
        return [one for got in self.rounds for some in got.reviews.values() for one in some]

    @property
    def mistakes(self) -> list:
        return [one for one in self.reviews if one.reportable()]

    def worst(self, most: int = 5) -> list:
        return sorted(self.mistakes, key=lambda one: -one.given_up())[:most]

    def scored(self, who: Player) -> int:
        """
        Total points, which is the only running number a drill keeps.

        **Not a score in a game**, and the difference is the point of the mode: it is a tally over
        independent hands, so it is comparable across sessions of different lengths in a way a
        game's final score is not.
        """
        return sum(one.points(who) for one in self.rounds)

    def summary(self) -> str:
        lines = []
        if self.rounds:
            tally = ', '.join(f'{self.name_of(who)} {self.scored(who)}' for who in self.players)
            lines.append(f'{len(self.rounds)} hands, {tally} points '
                         f'({self.scored(next(iter(self.players))) / len(self.rounds):.2f} a hand)')
        if self.reviews:
            lines.append(given_up(self.reviews))
        if self.unpriced:
            lines.append(f'{self.unpriced} decision(s) could not be priced')
        return '\n'.join(lines)

    def name_of(self, who: Player) -> str:
        """
        What to call this person on screen.

        `names` first, because a policy is not required to carry a display name and several use
        `__slots__`, so the view layer cannot write one onto them -- and a served model labelled
        `Fixed` in a summary is the class name leaking into the product.
        """
        if who in self.names:
            return self.names[who]
        player = self.players[who]
        return getattr(player, 'name', type(player).__name__)

    def __repr__(self) -> str:
        return (f'<drill over {len(self.rounds)} hand(s), '
                f'{len(self.reviews)} priced, {len(self.mistakes)} worth reporting>')

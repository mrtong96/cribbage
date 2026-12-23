"""
The drill: hands dealt from nil-nil that never finish a game (DESIGN.md §4.6b; version_5 §13.3).

**It removes the board rather than ignoring it.** The EV model does not read the board, so every hand
it plays from nil-nil is the same problem -- which makes each hand comparable to the last, and "you
gave up 0.3 points" mean the same thing on hand one and hand two hundred. A running score would be
a position the advice is blind to, so there is none: a hand is dealt, played, counted, and the next
one is dealt from nil-nil again.

**Its headline is what was given up, not what was scored.** Points scored over a drill measure the
deal; the gap between what was played and what the model would have played is the only number in
the mode that is about the person (version_5 §13.10).

**The role is said before the deal, and can be pinned.** Dealing and being dealt to are different
problems, and a drill starts every hand from the same board, so the role cannot be read off it.
`rotate` alternates it; without it every hand is dealt by `first`, which drills one role on purpose.

**Stopping is between hands, never mid-decision**: `stopping` is a flag the loop reads after each
hand, so no answer is ever half-taken.
"""
from __future__ import annotations

from version_6.src.game import driver
from version_6.src.game.view import Player, Seat, seating
from version_6.src.gui.session import Observing, Turn
from version_6.src.trainer.review import Reviewing, tally


class Drill:
    """
    Hands from nil-nil between two seats keyed by `Player`, each `once()` one hand.

    `on_move(who, state, action)`, `on_hand(turn)` and `on_pass(who, count)` are the renderer's
    callbacks, as a session's are; `turn.running` is that hand's own score, since a drill has no
    other.
    """

    def __init__(self, players: dict, size, advisor=None, seed: int = 0, first=Player.FIRST,
                 rotate: bool = True, watching=Player.FIRST, on_hand=None, on_move=None,
                 names=None, on_pass=None):
        self.players, self.size, self.advisor, self.seed = dict(players), size, advisor, seed
        self.first, self.rotate, self.watching = first, rotate, watching
        self.on_hand, self.on_move, self.on_pass = on_hand, on_move, on_pass
        self.names = dict(names or {})
        self.turns, self.stopping = [], False
        self.seated = {}
        for who, player in self.players.items():
            one = player if on_move is None else Observing(player, who, self._moved)
            if advisor is not None and (watching is None or who is watching):
                one = Reviewing(one, advisor)
            self.seated[who] = one
        self.live = {Player.FIRST: 0, Player.SECOND: 0}

    def _moved(self, who, state, action):
        if self.on_move is not None:
            self.on_move(who, state, action)

    def dealer_of(self, index: int):
        """Who deals hand `index`: the named dealer, alternating unless the role is pinned."""
        return self.first if not self.rotate or index % 2 == 0 else self.first.other

    def role_of(self, index: int, who) -> str:
        """`dealer` or `pone` for `who` in hand `index`, **said before the deal**."""
        return 'dealer' if self.dealer_of(index) is who else 'pone'

    def score(self) -> dict:
        """This hand's score by person as it stands, the play's pegs included."""
        return dict(self.live)

    def once(self) -> Turn:
        """Deal and play one hand from nil-nil, and return it."""
        index = len(self.turns)
        dealer = self.dealer_of(index)
        roles = seating(dealer)
        self.live = {Player.FIRST: 0, Player.SECOND: 0}
        seen = {who: len(one.reviews) for who, one in self.seated.items()
                if isinstance(one, Reviewing)}

        def award(seat, points, reason):
            self.live[roles[seat]] += points

        passed = None if self.on_pass is None else (
            lambda seat, count: self.on_pass(roles[seat], count))
        record, hand = driver.play_hand(self.seated, dealer, self.size, driver.nil(self.size),
                                        on_award=award, on_pass=passed,
                                        seed=self.seed * 1_000_003 + index)
        got = hand.resolve()
        running = {roles[Seat.PONE]: got['pone'], roles[Seat.DEALER]: got['dealer']}
        self.live = dict(running)
        reviews = {who: tuple(one.reviews[seen[who]:]) for who, one in self.seated.items()
                   if isinstance(one, Reviewing)}
        turn = Turn(index, tuple(record.board), dealer, record, hand, running, reviews)
        self.turns.append(turn)
        if self.on_hand is not None:
            self.on_hand(turn)
        return turn

    def run(self, hands: int = None) -> list:
        """Hands until `hands` have been dealt or `stopping` is set, which is read between hands."""
        while not self.stopping and (hands is None or len(self.turns) < hands):
            self.once()
        return self.turns

    def mine(self, who) -> list:
        return [one for turn in self.turns for one in turn.reviews.get(who, ())]

    def summary(self, who=Player.FIRST) -> str:
        """What was given up, per hand -- never a score, which would put the board back."""
        if not self.turns:
            return 'no hands dealt'
        return tally(self.mine(who), len(self.turns))

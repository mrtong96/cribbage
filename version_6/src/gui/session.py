"""
One live game, reviewed as it is played (DESIGN.md §4.6b; version_5 §13.1, §13.2, §13.8).

**The session owns no rules.** It hands two seats to `game.driver.play_game` and watches through
the driver's hand boundary. Every question comes from the engine and every answer goes back to it;
the board, the alternating deal and the moment the game ends are the driver's to know. What is
left here is what a renderer needs: which hand this is, the board it was played from, what was
laid as it went down, and what each decision cost.

**One advisor for the whole game**, unlike version_5, which rebuilt one per hand because its board
models were per hand. `trainer.advise.Advisor` asks the field which model answers at each board as
it prices, so a hand boundary moves nothing here.

**A session with no advisor still plays**: a missing model is a reason to show no advice, not to
refuse the game, and nobody is wrapped, so review costs nothing either.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from version_6.src.game import driver
from version_6.src.game.view import Player, Seat, seating
from version_6.src.trainer.review import Reviewing, tally


class Observing:
    """
    Reports each throw and lay as it is made, and decides nothing (version_5 §13.10).

    A renderer must draw the opponent's card the moment it goes down, and between a seat's own
    prompts and the hand boundary a whole play happens with no other callback. The wrapped seat's
    answer is returned unchanged, so watching cannot alter a hand.
    """

    __slots__ = ('player', 'who', 'on_move', 'name')

    def __init__(self, player, who, on_move):
        self.player, self.who, self.on_move = player, who, on_move
        self.name = getattr(player, 'name', type(player).__name__)

    def reseed(self, value: int) -> None:
        self.player.reseed(value)

    def choose(self, state):
        got = self.player.choose(state)
        #: after the decision and before it is priced, so the card shows as it is played
        self.on_move(self.who, state, got)
        return got


@dataclass(frozen=True, slots=True)
class Turn:
    """
    One finished hand. `board` is `(pone, dealer)` **by seat** and `running` is **by person**,
    deliberately different keys: a hand is scored per role and a scoreboard drawn per person, and
    conflating the two is version_3's seat-versus-role bug arriving in the view layer.
    """

    index: int
    board: tuple
    dealer: object
    record: object
    hand: object
    running: dict
    reviews: dict = field(default_factory=dict)

    @property
    def shows(self) -> dict:
        """What each seat's hand and the crib counted, by name: `pone`, `dealer`, `crib`."""
        return dict(zip(('pone', 'dealer', 'crib'), (int(one) for one in self.hand.shows())))

    @property
    def events(self) -> tuple:
        """
        Every award the hand could make, in §5.3's order, as `(seat, points, reason, counted)`.

        **`counted` is the rules' answer and not the view's**: `Hand.resolve` says on which row a
        seat crossed, and nothing after it was earned. A renderer that listed the play's awards
        and both shows regardless would show a game won on a go as though the hand went on, and
        hand the loser points nobody was there to score.
        """
        shows = self.shows
        rows = list(self.hand.heels) + list(self.record.awards) + [
            (Seat.PONE, shows['pone'], 'pone\'s show'),
            (Seat.DEALER, shows['dealer'], 'dealer\'s show'),
            (Seat.DEALER, shows['crib'], 'crib')]
        got = self.hand.resolve()
        upto = got['stopped'] + 1 if got['winner'] is not None else len(rows)
        return tuple((seat, points, reason, at < upto)
                     for at, (seat, points, reason) in enumerate(rows))

    def shown(self, who) -> tuple:
        """This person's mistakes and blunders in this hand."""
        return tuple(one for one in self.reviews.get(who, ()) if one.shown)


class Session:
    """
    One game between two seats keyed by `Player`, the person; the deal alternates underneath.

    `first` is who deals the first hand. `watching` is whose decisions are reviewed, or `None` for
    both -- one seat is what a learner wants, and halves the cost of the rollouts.
    `on_move(who, state, action)` and `on_hand(turn)` are the renderer's two callbacks, and
    `on_pass(who, count)` reports each go, which no seat is asked for.
    """

    def __init__(self, players: dict, size, advisor=None, seed: int = 0, first=Player.FIRST,
                 board=None, watching=None, on_hand=None, on_move=None, names=None,
                 on_pass=None):
        self.players, self.size, self.advisor, self.seed = dict(players), size, advisor, seed
        self.first, self.board, self.watching = first, board, watching
        self.on_hand, self.on_move, self.on_pass = on_hand, on_move, on_pass
        self.names = dict(names or {})
        self.turns, self.record, self.seated = [], None, {}
        self.live = self._opening()

    def _opening(self) -> dict:
        """The score by person before the first hand: the board, read through who deals first."""
        pone, dealer = (0, 0) if self.board is None else tuple(self.board)
        return {self.first: dealer, self.first.other: pone}

    def score(self) -> dict:
        """
        The score by person **as it stands now**, mid-hand included -- the hand's starting board
        plus every award the rules have made since. Capped at the target, because the play is
        finished out after a seat goes out and what it pegs then is never counted.
        """
        return {who: min(points, self.size.target) for who, points in self.live.items()}

    def _seat(self) -> dict:
        out = {}
        for who, player in self.players.items():
            one = player if self.on_move is None else Observing(player, who, self.on_move)
            if self.advisor is not None and (self.watching is None or who is self.watching):
                one = Reviewing(one, self.advisor)
            out[who] = one
        return out

    def play(self):
        """Play to the target, filling `turns` as hands finish. Returns the game's record."""
        self.turns, self.seated, seen = [], self._seat(), {}
        self.live = self._opening()
        order = (self.first, self.first.other)
        #: the driver's `FIRST` is whoever deals first, so its players are this session's in turn
        as_ours = {Player.FIRST: order[0], Player.SECOND: order[1]}
        dealer = [self.first]

        def after(one, hand, scores):
            fresh = {}
            for who, got in self.seated.items():
                if isinstance(got, Reviewing):
                    fresh[who] = tuple(got.reviews[seen.get(who, 0):])
                    seen[who] = len(got.reviews)
            turn = Turn(len(self.turns), tuple(one.board), dealer[0], one, hand,
                        {as_ours[who]: score for who, score in scores.items()}, fresh)
            self.turns.append(turn)
            self.live = dict(turn.running)
            dealer[0] = dealer[0].other
            if self.on_hand is not None:
                self.on_hand(turn)

        def award(who, points, reason):
            self.live[as_ours[who]] += points

        passed = None if self.on_pass is None else (
            lambda who, count: self.on_pass(as_ours[who], count))
        self.record = driver.play_game(self.seated[order[0]], self.seated[order[1]], self.size,
                                       seed=self.seed, board=self.board, on_hand=after,
                                       on_award=award, on_pass=passed)
        self._as_ours = as_ours
        return self.record

    @property
    def winner(self):
        return None if self.record is None else self._as_ours[self.record.winner]

    @property
    def reviews(self) -> list:
        return [one for turn in self.turns for got in turn.reviews.values() for one in got]

    def mine(self, who) -> list:
        return [one for turn in self.turns for one in turn.reviews.get(who, ())]

    def unpriced(self, who=None) -> int:
        return sum(one.unpriced for key, one in self.seated.items()
                   if isinstance(one, Reviewing) and (who is None or key is who))

    def name_of(self, who) -> str:
        if who in self.names:
            return self.names[who]
        player = self.players[who]
        return getattr(player, 'name', type(player).__name__)

    def summary(self, who=None) -> str:
        """Who won and by what, then what was given up over what was shown, with its coverage."""
        lines = []
        if self.record is not None:
            last = self.turns[-1].running
            win = self.winner
            lines.append(f'{self.name_of(win)} won {last[win]}-{last[win.other]} '
                         f'in {len(self.turns)} hand(s)')
        reviews = self.mine(who) if who is not None else self.reviews
        if reviews:
            lines.append(tally(reviews, len(self.turns)))
        unpriced = self.unpriced(who)
        if unpriced:
            lines.append(f'{unpriced} decision(s) could not be priced')
        return '\n'.join(lines)


def role_of(turn_dealer, who) -> str:
    """`dealer` or `pone`, for a person in a hand dealt by `turn_dealer`."""
    return 'dealer' if seating(turn_dealer)[Seat.DEALER] is who else 'pone'

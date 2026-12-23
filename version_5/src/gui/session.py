"""
One live game, reviewed as it is played (DESIGN.md §13.1, §13.2).

**The session owns no rules.** It hands two players to `game.driver.play_game` and watches. Every
question comes from the engine, every answer goes straight back to it, and the board, the deal's
alternation and the moment the game ends are the driver's to know (§3.4). What is left here is the
part a renderer actually needs: which hand we are on, what board it was played from, and what each
decision cost.

**The advisor changes between hands, which is the whole reason the driver has a hook.** A
board-aware model is a different model at every hand boundary -- a different `G`, a different
exploitability, possibly a different answer to whether that board was swept at all (§12.5) -- so an
advisor built once at the start of a game would price the ninth hand with the first hand's model.
`trainer.session.review_game` rebuilds per hand because it is replaying a record that already knows
the boards; a live game learns each board only as it arrives, so `on_hand` is where the next one is
built.

**A session with no advisors still plays.** version_3's rule, carried: spectating with no model
built is useful, and a missing artifact is a reason to show no advice rather than to refuse to
start. The players are then not wrapped at all, so the cost of review is not paid either.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from version_5.src.game import driver
from version_5.src.game.log import GameRecord, HandRecord
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat, seating
from version_5.src.rules.size import STANDARD, Size
from version_5.src.trainer.review import Reviewing, given_up


class Observing:
    """
    A wrapper that reports each card as it is laid, and decides nothing.

    §13.2's device again, for a different reader. `Reviewing` exists so a decision can be *priced*;
    this exists so a decision can be *drawn* -- a renderer has to show the opponent's card when it
    goes down, and the only callbacks a session has otherwise are its own seat's prompts and the
    hand boundary. Between those two a whole play happens invisibly.

    Delegation is total, exactly as it is for `Reviewing`: the wrapped player's choice is returned
    unchanged, so watching can never alter the course of a hand.
    """

    __slots__ = ('player', 'who', 'on_lay', 'on_throw')

    def __init__(self, player, who, on_lay=None, on_throw=None):
        self.player = player
        self.who = who
        self.on_lay = on_lay
        self.on_throw = on_throw

    def reseed(self, seed):
        self.player.reseed(seed)
        return self

    def discard(self, state) -> tuple:
        got = self.player.discard(state)
        if self.on_throw is not None:
            self.on_throw(self.who, state, got)
        return got

    def choose(self, state) -> int:
        got = self.player.choose(state)
        if self.on_lay is not None:
            # after the decision and before it is priced, so the card appears the moment it is
            # played rather than once the rollout behind the review has finished
            self.on_lay(self.who, state, got)
        return got


@dataclass(frozen=True, slots=True)
class Turn:
    """
    One finished hand: where it was played from, what happened, and what it cost.

    `board` is by `Seat` and `running` is by `Player`, and the two are deliberately different
    keys. §4.3 calls conflating them the source of seven version_3 bugs, and a renderer is exactly
    where it happens -- a scoreboard is drawn per person and a hand is scored per role.
    """

    index: int
    board: dict
    dealer: Player
    record: HandRecord
    running: dict
    #: `Player -> the reviews that player produced this hand`, empty where nobody was watching
    reviews: dict = field(default_factory=dict)

    @property
    def mistakes(self) -> dict:
        return {who: tuple(one for one in got if one.reportable())
                for who, got in self.reviews.items()}

    def __repr__(self) -> str:
        board = (self.board[Seat.PONE], self.board[Seat.DEALER])
        priced = sum(len(one) for one in self.reviews.values())
        return (f'<hand {self.index} from {board}, dealt by {self.dealer.name}: '
                f'{priced} priced>')


class Session:
    """
    One game between two players, with every decision reviewed as it happens.

    `players` is keyed by `Player`, which is the person; the deal alternates underneath and the
    session never derives one from the other.

    `advisor_for(board, dealer)` returns the advisor for one hand, where `board` is
    `(pone score, dealer score)` **by seat for that hand** -- the same signature
    `trainer.session.review_game` takes, so a live session and a replayed one are configured
    identically and cannot drift in what they price.

    `watching` names the player whose decisions are reviewed, or `None` for both. One seat is what
    a learner wants and halves the cost, since the play is sampled at hundreds of rollouts a
    decision (§12.6).
    """

    def __init__(self, players: dict, size: Size = STANDARD, advisor_for=None,
                 seed: int | None = None, first_dealer: Player = Player.FIRST,
                 opening: dict | None = None, watching: Player | None = None, on_hand=None,
                 names: dict | None = None, on_lay=None, on_throw=None):
        self.players = dict(players)
        self.names = dict(names) if names else {}
        self.size = size
        self.advisor_for = advisor_for
        self.seed = seed
        self.first_dealer = first_dealer
        self.opening = dict(opening) if opening else driver.nil(size)
        self.watching = watching
        self.on_hand = on_hand
        #: `(player, state, card)` as each card goes down, for a renderer drawing the pile
        self.on_lay = on_lay
        #: `(player, state, thrown)` as each seat throws, for a renderer drawing the crib
        self.on_throw = on_throw
        self.turns: list[Turn] = []
        self.record: GameRecord | None = None
        #: `Player -> Reviewing`, or the bare player where nothing is watching that seat
        self.seated: dict = {}
        self._seen: dict = {}
        self._dealer = first_dealer
        self._running = dict(self.opening)

    # --- the board -------------------------------------------------------------------------

    def board_for(self, dealer: Player, running: dict) -> dict:
        """`Seat -> score` for a hand dealt by `dealer` from this running board."""
        seats = seating(dealer)
        return {seat: running[seats[seat]] for seat in SEAT_SLOTS}

    def _advise(self) -> None:
        """Point every watching wrapper at the advisor for the hand about to be played."""
        if self.advisor_for is None:
            return
        board = self.board_for(self._dealer, self._running)
        got = self.advisor_for((board[Seat.PONE], board[Seat.DEALER]), self._dealer)
        for one in self.seated.values():
            if isinstance(one, Reviewing):
                one.advisor = got

    # --- playing ---------------------------------------------------------------------------

    def _seat(self) -> dict:
        """Wrap whoever is being watched; leave the rest bare so review costs nothing there."""
        out = {}
        for who, player in self.players.items():
            base = player
            if self.on_lay is not None or self.on_throw is not None:
                base = Observing(player, who, self.on_lay, self.on_throw)
            watched = self.advisor_for is not None and (
                self.watching is None or who is self.watching)
            out[who] = Reviewing(base, None) if watched else base
        return out

    def _after(self, record: HandRecord, running: dict) -> None:
        """
        The driver's hand boundary: close one `Turn`, then advise for the next hand.

        The board this hand was played from is the one held *before* the awards landed, so it is
        read off `self._running` rather than off the record -- by the time this is called the
        engine has already moved the board on.
        """
        board = self.board_for(self._dealer, self._running)
        fresh = {}
        for who, one in self.seated.items():
            if not isinstance(one, Reviewing):
                continue
            at = self._seen.get(who, 0)
            fresh[who] = tuple(one.reviews[at:])
            self._seen[who] = len(one.reviews)

        turn = Turn(len(self.turns), board, self._dealer, record, dict(running), fresh)
        self.turns.append(turn)

        self._running = dict(running)
        self._dealer = self._dealer.other        # §3.1: the deal alternates every hand
        self._advise()
        if self.on_hand is not None:
            self.on_hand(turn)

    def play(self) -> GameRecord:
        """Play to the target. Reviews accumulate in `self.turns` as the hands go by."""
        self.turns, self._seen = [], {}
        self._dealer, self._running = self.first_dealer, dict(self.opening)
        self.seated = self._seat()
        self._advise()
        self.record = driver.play_game(
            self.seated, size=self.size, first_dealer=self.first_dealer,
            opening=self.opening, seed=self.seed, on_hand=self._after)
        return self.record

    # --- what a renderer asks for ----------------------------------------------------------

    @property
    def reviews(self) -> list:
        return [one for turn in self.turns for got in turn.reviews.values() for one in got]

    @property
    def mistakes(self) -> list:
        return [one for one in self.reviews if one.reportable()]

    @property
    def unpriced(self) -> int:
        """
        Decisions an advisor declined to price. **Counted, not swallowed.**

        A play cannot be priced against a belief that cannot explain the cards already laid, which
        is what happens when the opponent is not the model the belief came from
        (`trainer.rollout.Inconsistent`). Declining is right; letting a report imply those
        decisions were reviewed is not.
        """
        return sum(one.unpriced for one in self.seated.values() if isinstance(one, Reviewing))

    def worst(self, most: int = 5) -> list:
        """The decisions that cost the most, which is what a review screen opens on."""
        return sorted(self.mistakes, key=lambda one: -one.given_up())[:most]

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

    def summary(self) -> str:
        lines = []
        if self.record is not None:
            winner = self.record.winner
            scores = self.record.scores
            lines.append(f'{self.name_of(winner)} wins '
                         f'{scores[winner]}-{scores[winner.other]} '
                         f'in {len(self.record.hands)} hands')
        if self.reviews:
            lines.append(given_up(self.reviews))
        if self.unpriced:
            lines.append(f'{self.unpriced} decision(s) could not be priced')
        return '\n'.join(lines)

    def __repr__(self) -> str:
        return (f'<session over {len(self.turns)} hand(s), '
                f'{len(self.reviews)} priced, {len(self.mistakes)} worth reporting>')

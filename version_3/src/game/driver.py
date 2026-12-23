"""
A real game of cribbage (DESIGN.md §12.1).

§9.4.10 excuses the *solver* from modelling the endgame. It does not excuse the driver: a game
needs the 121-point board, dealer alternation, and the correct show order. The non-dealer counts
first, and that decides every game where both would cross 121 — so points are awarded one event
at a time and the game stops the moment someone gets there, mid-count if that is where it falls.

Everything runs through the `Player` protocol, so the same driver serves the bots, §11's ladder
and §12's GUI. Every hand emits a §11.5 log row, and `replay_hand` reconstructs a hand from that
row alone.
"""
import time
from dataclasses import dataclass, field, replace

import numpy as np

from version_3.src.core import cards, pegging, scoring, tables
from version_3.src.core.seats import DEALER, NON_DEALER, SEATS, Roles, other
from version_3.src.game import log as log_module
from version_3.src.game.player import DiscardContext, PlayContext

TARGET = 121

#: A loser who fails to reach these is skunked, and double-skunked. Both are match-scoring
#: conventions rather than rules of play — they change what a win is worth, never how a hand is
#: scored — which is why they live on the result rather than on the board.
SKUNK_LINE = 91
DOUBLE_SKUNK_LINE = 61

#: how points arrived, in the order the rules award them
HEELS, PEG, SHOW, CRIB = 'heels', 'peg', 'show', 'crib'


class GameOver(Exception):
    """Raised the instant a seat reaches the target, so no later points are awarded."""

    def __init__(self, winner: int):
        super().__init__(f'seat {winner} reached the target')
        self.winner = winner


@dataclass
class Board:
    """The pegging board. Awards points one event at a time and stops at the target."""
    scores: list[int] = field(default_factory=lambda: [0, 0])
    target: int = TARGET
    events: list[tuple[int, int, str]] = field(default_factory=list)

    def award(self, seat: int, points: int, reason: str) -> None:
        if points <= 0:
            return
        self.scores[seat] += points
        self.events.append((seat, points, reason))
        if self.scores[seat] >= self.target:
            raise GameOver(seat)

    @property
    def winner(self) -> int | None:
        for seat in SEATS:
            if self.scores[seat] >= self.target:
                return seat
        return None


@dataclass
class HandResult:
    dealer: int
    dealt: tuple[tuple[int, ...], tuple[int, ...], int]   # dealer six, non-dealer six, starter
    keeps: tuple[tuple[int, ...], tuple[int, ...]]
    crib: tuple[int, ...]
    points: tuple[int, int]
    record: np.void
    winner: int | None
    #: this hand's `(seat, points, reason)` awards, in the order the rules gave them. Sliced out
    #: of the board rather than recomputed, so a phase breakdown can never disagree with the
    #: score — and so a hand cut short by someone reaching 121 shows only what was actually won.
    events: tuple = ()
    #: the full pegging history, empty unless `track_history` was set (see `pegging.PegPlay`)
    history: tuple = ()


def deal(rng: np.random.Generator) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Six to the dealer, six to the non-dealer, and the cut, from one shuffled deck."""
    deck = np.array([int(c) for c in cards.get_deck()])
    rng.shuffle(deck)
    return (
        tuple(sorted(int(c) for c in deck[:6])),
        tuple(sorted(int(c) for c in deck[6:12])),
        int(deck[12]),
    )


def discard_slot(six: tuple[int, ...], thrown: tuple[int, int]) -> int:
    """Which of the 15 choices this discard is, over the sorted six (§5.6's shared ordering)."""
    thrown = set(int(c) for c in thrown)
    for slot, (left, right) in enumerate(tables.DISCARD_PAIRS):
        if {six[left], six[right]} == thrown:
            return slot
    raise ValueError(f'{cards.format_cards(thrown)} is not two of {cards.format_cards(six)}')


def play_hand(players, dealer: int, dealt, board: Board, game_log: log_module.GameLog = None,
              game_id: int = 0, deal_id: int = 0, hand_no: int = 0,
              track_history: bool = False) -> HandResult:
    """
    One hand, start to finish, awarding points in rules order.

    **Seats are fixed; roles rotate.** `DEALER` and `NON_DEALER` name *seats* — which player is
    which — while `dealer` names the seat currently holding the deal, and that alternates. The
    two must not be conflated: doing so silently hands the crib, the second count and the
    pegging dealer's position to the same seat every hand, which shows up as one player winning
    almost every game even when both play identically.

    Args:
        players: indexed by seat.
        dealt: `(dealer six, non-dealer six, starter)` — by *role*, so a replay can hand back
            exactly the cards the log recorded. Passed in rather than drawn here for that reason.
        track_history: keep the full pegging history for display (§12.2). Off by default; it
            costs about a third of the time to play a hand, which the learner should not pay.
    """
    roles = Roles(dealer=dealer)               # the one seat<->role translation (§12.1)
    pone = roles.pone
    dealer_six, non_dealer_six, starter = dealt
    six = {dealer: tuple(dealer_six), pone: tuple(non_dealer_six)}
    before = tuple(board.scores)
    first_event = len(board.events)
    winner = None

    keeps, crib, slots = {}, [], {}
    for seat in SEATS:
        thrown = players[seat].discard(DiscardContext(
            hand=six[seat], is_dealer=(seat == dealer),
            scores=tuple(board.scores), target=board.target,
        ))
        thrown = tuple(int(c) for c in thrown)
        if len(set(thrown)) != 2 or not set(thrown) <= set(six[seat]):
            raise ValueError(f'seat {seat} discarded cards it does not hold')
        slots[seat] = discard_slot(six[seat], thrown)
        keeps[seat] = tuple(c for c in six[seat] if c not in thrown)
        crib.extend(thrown)

    # `PeggingHand` speaks in roles, so translate both ways around it
    hand = pegging.PeggingHand(
        dealer_ranks=[c & 0xF for c in keeps[dealer]],
        non_dealer_ranks=[c & 0xF for c in keeps[pone]],
        track_history=track_history,
    )
    seat_of_role = {role: roles.seat_of(role) for role in SEATS}
    choices: list[int] = []
    # the suited cards each seat still holds, so the history can name the card actually played.
    # `PeggingHand` deals in ranks alone, and a display that fabricates a suit from a rank shows
    # cards nobody played — every suit reads as clubs, duplicates included.
    unplayed = {seat: list(keeps[seat]) for seat in SEATS}

    try:
        # the cut. A Jack is 2 to the dealer, scored before a card is played
        board.award(dealer, scoring.his_heels(starter), HEELS)

        while not hand.is_done:
            acting = seat_of_role[hand.to_act]
            legal = hand.legal_plays()
            rank = players[acting].play(PlayContext(
                hand=hand, own_cards=keeps[acting], starter=starter,
                scores=tuple(board.scores), target=board.target,
            ))
            if rank not in legal:
                raise ValueError(f'seat {acting} played an illegal rank {rank}')
            choices.append(legal.index(rank))

            snapshot = list(hand.points)
            entry_index = len(hand.history)
            hand.play(rank)
            if track_history:
                # `play` appends this card first, then any go or last-card award behind it
                played = next(c for c in unplayed[acting] if (c & 0xF) == rank)
                unplayed[acting].remove(played)
                hand.history[entry_index] = replace(hand.history[entry_index], card=played)
            for role, seat in seat_of_role.items():
                # a play can score for either side: the card scores, or it forces the go
                board.award(seat, hand.points[role] - snapshot[role], PEG)

        # the show, in rules order: the non-dealer counts first, then the dealer, then the crib
        board.award(pone, scoring.score_show(keeps[pone], starter), SHOW)
        board.award(dealer, scoring.score_show(keeps[dealer], starter), SHOW)
        board.award(dealer, scoring.score_show(crib, starter, is_crib=True), CRIB)
    except GameOver as over:
        winner = over.winner

    points = tuple(board.scores[seat] - before[seat] for seat in SEATS)
    record = None
    if game_log is not None:
        record = game_log.append(
            game_id=game_id, deal_id=deal_id, hand_no=hand_no, dealer_seat=dealer,
            cards=list(dealer_six) + list(non_dealer_six) + [starter],
            # slots and cards are stored by role, so a replay does not need the seat map
            discards=log_module.pack_discards(slots[pone], slots[dealer]),
            plays=log_module.pack_plays(choices),
            score_before=list(before), points=list(points),
        )

    return HandResult(
        dealer=dealer, dealt=dealt,
        keeps=(keeps[NON_DEALER], keeps[DEALER]),   # indexed by seat
        crib=tuple(crib), points=points, record=record, winner=winner,
        events=tuple(board.events[first_event:]), history=tuple(hand.history),
    )


@dataclass
class GameResult:
    winner: int
    scores: tuple[int, int]
    hands: list[HandResult]
    board: Board

    @property
    def margin(self) -> int:
        return self.scores[self.winner] - self.scores[1 - self.winner]

    @property
    def loser_score(self) -> int:
        return self.scores[1 - self.winner]

    @property
    def skunk(self) -> bool:
        """The loser failed to reach 91 — worth a double game in most conventions."""
        return self.loser_score < SKUNK_LINE

    @property
    def double_skunk(self) -> bool:
        """
        The loser failed to reach 61 — a triple game, and rare.

        Every double skunk is also a skunk, so the two are nested rather than exclusive; code
        that tallies match points wants `double_skunk` checked first.
        """
        return self.loser_score < DOUBLE_SKUNK_LINE

    @property
    def game_points(self) -> int:
        """What the win is worth under the common 1/2/3 convention."""
        if self.double_skunk:
            return 3
        return 2 if self.skunk else 1


def play_game(players, rng: np.random.Generator, first_dealer: int = DEALER,
              target: int = TARGET, game_log: log_module.GameLog = None,
              game_id: int = 0, max_hands: int = 60,
              track_history: bool = False, on_hand=None) -> GameResult:
    """
    Deal, play and score hands with the deal alternating until someone reaches `target`.

    `on_hand(result, board)` fires after each hand, which is how §12.2's between-hands summary
    is shown without the interface having to run the loop itself.
    """
    board = Board(target=target)
    dealer = first_dealer
    hands = []

    for hand_no in range(max_hands):
        result = play_hand(
            players, dealer, deal(rng), board, game_log,
            game_id=game_id, deal_id=(game_id << 8) | hand_no, hand_no=hand_no,
            track_history=track_history,
        )
        hands.append(result)
        if on_hand is not None:
            on_hand(result, board)
        if board.winner is not None:
            return GameResult(board.winner, tuple(board.scores), hands, board)
        dealer = other(dealer)

    raise RuntimeError(f'no winner after {max_hands} hands; scores {board.scores}')


# --------------------------------------------------------------------------------------
# replay (§11.5)
# --------------------------------------------------------------------------------------

def replay_hand(record: np.void, target: int = TARGET, wrap=None,
                track_history: bool = True) -> HandResult:
    """
    Reconstruct a hand from its log row alone.

    The row stores *choices*, not outcomes — a 4-bit index into the 15 discards per seat, and
    2-bit indices into `legal_plays()` — so a replay is the rules engine making the same
    selections again rather than a second implementation reading back a result. That is what
    lets a corpus be re-scored after a rules fix instead of discarded.

    The two seats share one `plays` field, in play order, so a single stream is dealt out to
    whichever seat is on turn — which the rules already determine.

    `wrap(seat, player) -> player` decorates each replay seat before it plays, which is how
    §12.4 attaches the EV surface to a logged hand: the decisions still come from the record,
    but an observer sees every position they were made in. It exists so review does not need a
    second replay implementation to drift away from this one.

    `track_history` defaults to on here, the opposite of `play_hand`: a replay exists to be
    looked at, and the per-hand cost is irrelevant against reading the row off disk.
    """
    cards_in = [int(c) for c in record['cards']]
    dealt = (tuple(cards_in[:6]), tuple(cards_in[6:12]), cards_in[12])
    pone_slot, dealer_slot = log_module.unpack_discards(int(record['discards']))
    shared = _SharedChoices(log_module.unpack_plays(int(record['plays'])))

    # the slots were stored by role; hand them to the seats that held those roles
    dealer_seat = int(record['dealer_seat'])
    players = {
        dealer_seat: _ReplaySeat(dealer_slot, shared),
        other(dealer_seat): _ReplaySeat(pone_slot, shared),
    }
    if wrap is not None:
        players = {seat: wrap(seat, player) for seat, player in players.items()}
    board = Board(scores=[int(v) for v in record['score_before']], target=target)
    return play_hand(players, dealer_seat, dealt, board, track_history=track_history)


class _SharedChoices:
    """The single play stream, consumed in the order the rules put seats on turn."""

    def __init__(self, choices: list[int]):
        self.choices = choices
        self.position = 0

    def next(self) -> int:
        choice = self.choices[self.position] if self.position < len(self.choices) else 0
        self.position += 1
        return choice


class _ReplaySeat:
    def __init__(self, discard_slot_index: int, shared: _SharedChoices):
        self.discard_slot = discard_slot_index
        self.shared = shared

    def discard(self, context: DiscardContext) -> tuple[int, int]:
        left, right = tables.DISCARD_PAIRS[self.discard_slot]
        return context.hand[left], context.hand[right]

    def play(self, context: PlayContext) -> int:
        legal = context.legal_plays()
        return legal[min(self.shared.next(), len(legal) - 1)]

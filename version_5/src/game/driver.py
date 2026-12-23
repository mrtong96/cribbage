"""
A whole game: hands until somebody reaches the target (DESIGN.md §3.1, §3.4, §9.6).

§5.3 and `rules/hand.py` own one hand. This owns the sequence of them, which is three rules and no
more: the deal alternates, the board carries across, and the game stops the moment a hand ends it.

**Not compiled, and that is a decision rather than an omission.** The pattern elsewhere is that a
rule the solver *walks* is compiled (§6.5) -- but the solver never walks a game. §5.7's induction
solves *boards*, reading each successor's value as a constant, so a sequence of hands is something
only the oracle plays, and §7.1 allows that to be slow.

**An opening score is a parameter** (§9.6), because a full-game ladder cannot resolve a claim about a
thin region of the lattice at any pair count: a game passes about nine hand boundaries and the top
three boards hold 0.05% of them. Measuring there means *starting* there.

**Seats versus people is the trap this module is closest to** (§13.1). `seating` is the one place the
two meet, and the check that catches a confusion is cheap: identical players, with the first deal
alternating, must come out symmetric.
"""
from __future__ import annotations

import numpy as np

from version_5.src.game.log import GameRecord, HandRecord
from version_5.src.jit import dealing
from version_5.src.rules import hand as hands
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat, seating
from version_5.src.rules.size import STANDARD, Size

#: a backstop, not a rule. §3.4 proves a game must end -- every hand awards at least one point, so
#: the total strictly increases -- and if this ever trips, that proof is wrong and the loop would
#: otherwise hang.
MAX_HANDS = 400


def nil(size: Size = STANDARD) -> dict[Player, int]:
    """The usual opening board."""
    return {player: 0 for player in Player}


def play_game(players: dict[Player, object], size: Size = STANDARD,
              first_dealer: Player = Player.FIRST, opening: dict[Player, int] = None,
              seed: int | None = None, max_hands: int = MAX_HANDS, on_hand=None) -> GameRecord:
    """
    Play until somebody wins, recording every hand.

    Args:
        players: one object per person, each answering `discard(state)` and `choose(state)`, where
            `state` is that seat's `PlayerState` (§6.1). Addressed by `Player` and asked by `Seat`,
            which is the join `seating` owns -- and the seat the question is about is carried on
            the state, so the join happens here and not in the policy.
        first_dealer: who deals the opening hand. A parameter rather than a coin flip because
            §9.2's paired games swap exactly this and nothing else, and a driver deciding it
            internally could not be paired.
        opening: the board to start from, or `None` for nil-nil (§9.6).
        seed: seeds the dealer, so the same seed deals the same cards. Two games given one seed get
            one deck sequence, which is what §9.2's pairing holds fixed.
        on_hand: called as `on_hand(record, running)` after each hand is scored, where `record` is
            that hand's `HandRecord` and `running` is the board it left. **For an observer, and it
            cannot change the game**: the return value is discarded and the call happens after the
            hand is already recorded.

            This exists so a renderer can draw between hands (§13.1). The alternative -- a view
            layer running its own loop over `rules.hand.play` -- would have to decide when the
            target is crossed and when `max_hands` binds, which is a second implementation of §3.4
            outside the engine. A replay can get away with that because the record tells it when
            the game ended; a live session cannot.
    """
    if seed is not None:
        dealing.seed(seed)
    running = dict(opening) if opening else nil(size)
    if any(score >= size.target for score in running.values()):
        raise ValueError(f'{running} is already a won game, so there is nothing to play')

    deck, into = dealing.fresh(size), _scratch(size)
    dealer = first_dealer
    record: list[HandRecord] = []

    for _ in range(max_hands):
        seats = seating(dealer)
        board = {seat: running[seats[seat]] for seat in SEAT_SLOTS}
        deal = hands.deal(size, deck, into)

        laid: list[int] = []

        def discard(state, _seats=seats):
            return players[_seats[state.seat]].discard(state)

        def choose(state, _seats=seats, _laid=laid):
            card = players[_seats[state.seat]].choose(state)
            _laid.append(card)
            return card

        played = hands.play(deal, board, size, discard, choose)
        for seat in SEAT_SLOTS:
            running[seats[seat]] = played.scores[seat]
        record.append(HandRecord(dealer, deal, _thrown(deal, played, size),
                                 tuple(laid), played.awards, dict(running)))
        if on_hand is not None:
            # after the append, so an observer sees the hand the record holds rather than one the
            # game has not committed to yet, and `running` is already the board the next deal starts
            # from -- which is what a renderer between hands is drawing
            on_hand(record[-1], dict(running))

        if played.winner is not None:
            return GameRecord(tuple(record), running, seats[played.winner], first_dealer,
                              dict(opening) if opening else nil(size), size, seed,
                              {p: type(players[p]).__name__ for p in Player})
        dealer = dealer.other                    # §3.1: the deal alternates every hand

    raise RuntimeError(
        f'no winner after {max_hands} hands, which contradicts §3.4 -- every hand awards at least '
        f'one point, so the total strictly increases and a game must end')


def _scratch(size: Size):
    return np.zeros((2, size.dealt), dtype=np.int64)


def _thrown(deal: hands.Deal, played: hands.Hand, size: Size) -> dict[Seat, tuple[int, ...]]:
    """What each seat discarded, recovered from what it kept -- the record needs both."""
    return {seat: tuple(card for card in deal.held(seat) if card not in played.kept[seat])
            for seat in SEAT_SLOTS}

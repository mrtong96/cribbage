"""
A readable surface over one hand (DESIGN.md §3.4, §5.3).

**No rules live here.** The order of §5.3's events and the crossing that ends a hand are in
`jit/hand.py`, because the solver's leaf walks exactly that (§5.6); the play is in `jit/play.py` for
the same reason. What is left is composition: deal the decisions out to the caller, score the three
counts through §3.3's table, and hand the pieces to the kernel.

The one thing this module does decide is **when to stop asking**. A driver should not ask a player
for a card after the game is over, so the play is walked award by award and abandoned at a crossing.
The kernel would give the same answer either way -- it discards awards after a crossing -- but a
player being asked to play a card in a finished game is a bug a person would notice.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from version_5.src.jit import dealing
from version_5.src.jit import hand as kernel
from version_5.src.jit import play as play_kernel
from version_5.src.rules import show
from version_5.src.rules.cards import is_jack
from version_5.src.rules.play import Award, Play
from version_5.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_5.src.rules.size import STANDARD, Size
from version_5.src.state.player import PlayerState
from version_5.src.state.solver import SolverState


@dataclass(frozen=True, slots=True)
class Deal:
    """What chance produced: `dealt` cards to each seat, and the starter."""

    pone: tuple[int, ...]
    dealer: tuple[int, ...]
    starter: int

    def held(self, seat: Seat) -> tuple[int, ...]:
        return self.pone if seat is Seat.PONE else self.dealer


@dataclass(frozen=True, slots=True)
class Hand:
    """
    What one hand produced -- and **§6.1's observer level**.

    The top of §6.1's three levels: everything there is to know about a hand, for the readers that
    are not playing it. Both seats' keeps, the crib, the starter, and what happened. A policy is
    never given one of these; it gets a `PlayerState` projected through a `SolverState` (§6.1), and
    the narrowing happens once, there.

    It is this type rather than a separate `ObserverState` because a second full-information record
    of a hand would be a third implementation of one thing, beside this and `log.HandRecord`.

    `awards` is the ordered sequence and `scores` is where it left the board. Sum the awards rather
    than differencing the scores if you want what a seat *took*: the two differ exactly when the hand
    was cut short, and that difference is the endgame.
    """

    awards: tuple[Award, ...]
    scores: dict[Seat, int]
    winner: Seat | None
    kept: dict[Seat, tuple[int, ...]]
    crib: tuple[int, ...]
    starter: int

    @property
    def over(self) -> bool:
        return self.winner is not None


def deal(size: Size = None, deck=None, into=None) -> Deal:
    """
    One deal, through the compiled dealer (§3.1).

    A thin wrapper over `jit/dealing.deal`, so that the oracle, the driver and the solver all draw
    from the same sampler. Two dealers would mean the oracle measured a different game from the one
    being played, which nothing downstream would report (§6.5).

    Reproducibility is by seeding the kernel's generator -- `jit.dealing.seed(n)` -- rather than by
    passing a generator in. numba keeps its own stream, per thread, so a parallel sweep seeds each
    worker and gets independent deals (§8.6).

    `deck` and `into` are reusable scratch; a loop over deals should allocate them once and pass them
    back, and this allocates only for callers that do not care.
    """
    size = STANDARD if size is None else size
    deck = dealing.fresh(size) if deck is None else deck
    into = np.zeros((2, size.dealt), dtype=np.int64) if into is None else into
    starter = int(dealing.deal(deck, size.dealt, into))
    return Deal(tuple(int(c) for c in into[0]), tuple(int(c) for c in into[1]), starter)


def _validate(deal: Deal, thrown: dict[Seat, tuple[int, ...]], size: Size) -> None:
    """Refuse an impossible deal or discard before anything is scored."""
    seen: set[int] = set()
    for seat in SEAT_SLOTS:
        held = deal.held(seat)
        if len(held) != size.dealt:
            raise ValueError(f'{seat.name} was dealt {len(held)} cards, not {size.dealt}')
        if deal.starter in held:
            raise ValueError(f'the starter is also in the {seat.name} hand')
        got = thrown[seat]
        if len(got) != size.thrown or len(set(got)) != size.thrown:
            raise ValueError(f'{seat.name} must throw {size.thrown} distinct cards, got {got}')
        if not set(got) <= set(held):
            raise ValueError(f'{seat.name} threw cards it does not hold: {got}')
        seen |= set(held)
    if len(seen) != 2 * size.dealt:
        raise ValueError('the two hands overlap')


def asked_to_discard(deal: Deal, scores: dict[Seat, int], seat: Seat, size: Size) -> PlayerState:
    """
    §5.3's event 0 as a `PlayerState`: what a seat may see when it is asked for its throw.

    **The starter is `None` here, and that is the rule rather than a gap.** The cut is event 1 and
    the discard is event 0, so a seat choosing its throw has not seen it -- which is the whole
    reason §5.4's discard integrates over the starter instead of reading one.

    Everything else is empty for the same reason: nothing has been laid, nothing has been thrown
    yet by this seat, the count is zero and the opponent still holds a full hand. What is *not*
    empty is `scores`, and that is the point of asking through a projection at all -- a board-aware
    discard reads the board from here (§5.2, §9.1).
    """
    return PlayerState(seat=seat, held=tuple(int(card) for card in deal.held(seat)), thrown=(),
                       starter=None, laid=(), gone=(), total=0,
                       opponent_cards=size.dealt,
                       scores=tuple(int(scores[one]) for one in SEAT_SLOTS), size=size)


def play(deal: Deal, scores: dict[Seat, int], size: Size, discard, choose) -> Hand:
    """
    Run one hand from a board and stop the moment somebody reaches the target.

    Args:
        discard: `(state) -> the cards that seat throws to the crib`.
        choose: `(state) -> the card that seat lays`, asked once per lay.

    **Both take a `PlayerState` and nothing else** (§6.1). They used to differ -- the discard was
    handed `(seat, held)` and the play a projection -- which left the discard unable to see the
    board it was discarding at. That is not a missing convenience: §5.4 prices a throw against `W`,
    so a board-aware model whose discard cannot read the score is board-aware in one of its two
    stages. version_4 measured the split at the corner as +0.056 from the opening and +0.040 from
    the discard, so it is not the smaller half by much.

    Passing the projection also moves §6.1's invariant from the argument list to the type: `held`
    and `seat` happened not to include the opponent's cards, where `PlayerState` holds no path to
    them at all and carries the opponent's hand as a count.

    Those two are the only decisions; everything else is the order, and the order is in the kernel.
    """
    # event 0 -- the discard. Nothing scores, so nothing can end here.
    thrown = {seat: tuple(discard(asked_to_discard(deal, scores, seat, size)))
              for seat in SEAT_SLOTS}
    _validate(deal, thrown, size)
    kept = {seat: tuple(card for card in deal.held(seat) if card not in thrown[seat])
            for seat in SEAT_SLOTS}
    crib = thrown[Seat.PONE] + thrown[Seat.DEALER]

    # event 3 -- the play. Walked here rather than inside the kernel because each lay is a decision,
    # and abandoned at a crossing so no player is asked for a card in a finished game.
    running = np.array([scores[Seat.PONE], scores[Seat.DEALER]], dtype=np.int64)
    laid = np.zeros((kernel.room(size), 3), dtype=np.int64)
    laid_n = 0
    board = Play(kept[Seat.PONE], kept[Seat.DEALER], size)
    # The live board, tracked only to know when to stop asking for cards. Both rules it needs --
    # who takes heels, and what counts as crossing -- come from the kernel rather than being
    # restated here, so this cannot drift from what `resolve` decides below (§6.5).
    ahead = running.copy()
    kernel.apply_heels(ahead, int(is_jack(deal.starter, size)))
    while not board.done and not kernel.over(ahead, size.target):
        # §6.1: the policy is asked through a projection, never handed the play. `ahead` rather than
        # `running` because the board a seat can see is the live one, mid-hand pegs included.
        live = SolverState.at_play(board, {s: int(ahead[slot_of(s)]) for s in SEAT_SLOTS},
                                   deal.starter, thrown)
        card = choose(live.asked())
        for award in board.lay(card):
            laid[laid_n] = (slot_of(award.seat), award.points,
                            play_kernel.REASONS.index(award.reason))
            ahead[slot_of(award.seat)] += award.points
            laid_n += 1

    # events 4, 5 and 6 -- the counts, through S3.3's scorer
    shows = np.array([show.score(kept[Seat.PONE], deal.starter, size, False),
                      show.score(kept[Seat.DEALER], deal.starter, size, False),
                      show.score(crib, deal.starter, size, True)], dtype=np.int64)

    # events 2 to 6, in order, and the crossing that ends them
    out = kernel.buffer(size)
    written, winner = kernel.resolve(running, int(is_jack(deal.starter, size)),
                                     laid, laid_n, shows, size.target, out)

    awards = tuple(Award(SEAT_SLOTS[int(out[i, play_kernel.SEAT])],
                         int(out[i, play_kernel.POINTS]),
                         kernel.REASONS[int(out[i, play_kernel.REASON])])
                   for i in range(written))
    return Hand(awards,
                {Seat.PONE: int(running[0]), Seat.DEALER: int(running[1])},
                None if winner == kernel.NOBODY else SEAT_SLOTS[winner],
                kept, crib, deal.starter)

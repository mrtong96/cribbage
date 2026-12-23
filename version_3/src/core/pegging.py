"""
The play (pegging) phase, per the ACC ruleset (DESIGN.md §2.2, §6.2).

Entirely new code — version_2 had no pegging scorer — which makes it the most likely place
for a silent rules bug to poison every downstream EV. It is specified by
`version_3/tests/test_pegging_scoring.py`, which was written first.

Everything here works in **ranks** (0 = A .. 12 = K). Suits never enter: pegging scoring is
purely rank-based, and so is the deck composition a player can infer from their own hand
(§9.3.2). Runs compare ranks, so J, Q and K are distinct and ranks do not wrap K -> A; the
count uses values, so T/J/Q/K are all 10.
"""
import functools
from dataclasses import dataclass, field
from enum import Enum, auto

from version_3.src.core import cards
from version_3.src.core.cards import RANK_VALUES
from version_3.src.core.seats import DEALER, NON_DEALER, other  # noqa: F401  (re-exported)

MAX_COUNT = 31
FIFTEEN = 15

# points for 2, 3 or 4 of a kind at the end of the current pile
_MATCH_SCORES = {2: 2, 3: 6, 4: 12}


@functools.lru_cache(maxsize=1 << 17)
def _score_play_cached(pile: tuple, count: int) -> int:
    """`score_play` on a hashable pile. Split out so the result can be memoized."""
    return _score_play(list(pile), count)


def score_play(pile_ranks, count: int = None) -> int:
    """
    Points for the card just played.

    Memoized on the pile, which repeats heavily: a pegging pile is at most eight ranks and the
    same short sequences recur constantly, both across the hands of a training run and across
    the branches of a search. Profiling training put this at the top of the self-time list with
    440,000 calls per 20,000 episodes — roughly twenty-two a hand, since every heuristic prior
    scores each legal play before one is chosen.

    Args:
        pile_ranks: every rank played since the last reset, most recent last.
        count: the running total after this play. Derivable from the pile, so it is optional;
            the hot loop passes it to avoid re-summing.
    """
    pile = tuple(int(r) for r in pile_ranks)
    if not pile:
        return 0
    if count is None:
        count = sum(RANK_VALUES[rank] for rank in pile)
    return _score_play_cached(pile, int(count))


def _score_play(pile_ranks, count: int = None) -> int:
    """The uncached computation."""
    pile = [int(r) for r in pile_ranks]
    if not pile:
        return 0
    if count is None:
        count = sum(RANK_VALUES[rank] for rank in pile)

    score = 0

    if count == FIFTEEN:
        score += 2
    if count == MAX_COUNT:
        score += 2

    # pairs / trips / quads: the trailing block of equal ranks
    matched = 1
    while matched < len(pile) and pile[-1 - matched] == pile[-1]:
        matched += 1
    score += _MATCH_SCORES.get(matched, 0)

    # runs: the longest trailing window that is a gapless set of distinct ranks, in any order
    longest_run = 0
    for length in range(3, len(pile) + 1):
        window = pile[-length:]
        if len(set(window)) == length and max(window) - min(window) == length - 1:
            longest_run = length
    score += longest_run

    return score


class PegReason(Enum):
    """Why points were awarded. PLAY carries the 2 for 31, so GO and LAST_CARD are always 1."""
    PLAY = auto()
    GO = auto()
    LAST_CARD = auto()


@dataclass(frozen=True)
class PegEvent:
    seat: int
    points: int
    reason: PegReason


@dataclass(frozen=True)
class PegPlay:
    """
    One entry in the hand's play history: a card, or a go/last-card award.

    The pile is cleared whenever the count resets (a 31, or both seats saying go), because the
    *rules* only care about the current run of cards. A person reading the hand back cares about
    all of it, so the history is kept separately and never cleared — `starts_count` marks where
    each fresh count began, which is what lets a renderer show the whole hand with the resets
    visible rather than showing one fragment and dropping the rest.
    """
    seat: int
    rank: int | None          # None for a go or last-card award, which play no card
    count_after: int          # the count once this entry landed, before any reset
    points: int
    reason: PegReason | None  # None for a card that scored nothing
    starts_count: bool        # this entry opened a fresh count
    #: the actual suited card, when something knows it. Pegging is played in ranks — suits never
    #: affect it (§9.4.1) — so this hand cannot fill it in; `driver.play_hand` does, because it
    #: holds both seats' real cards. A display must render the rank as text when this is None
    #: rather than invent a suit: suit 0 is clubs, so a bare rank drawn as a card silently turns
    #: the whole pile into clubs and can show the same card twice.
    card: int | None = None


@dataclass
class PeggingHand:
    """
    One pegging hand as a state machine.

    `play()` advances through gos automatically — awarding go points and resetting the count
    until it reaches a seat that actually holds a legal card — so `to_act` always has a real
    decision and the learner never sees a forced move (§6.2).
    """
    dealer_ranks: list[int]
    non_dealer_ranks: list[int]

    count: int = 0
    pile: list[int] = field(default_factory=list)
    points: list[int] = field(default_factory=lambda: [0, 0])
    events: list[PegEvent] = field(default_factory=list)
    #: keep a full `PegPlay` history? Off by default: it costs ~34% of the time to play a hand
    #: (14.1 -> 18.9 us), which the learner pays across millions of episodes for something only
    #: a human reader wants. The interface turns it on; the trainer leaves it off.
    track_history: bool = False
    #: every play and award in order, across count resets (see `PegPlay`). Empty unless
    #: `track_history`.
    history: list = field(default_factory=list)
    #: True when the hand ran out on exactly 31, which scores 2 *instead of* the last card
    closed_on_thirty_one: bool = False

    def __post_init__(self):
        # index by seat, so hands[DEALER] and hands[NON_DEALER] read naturally
        self.hands = [
            sorted(int(r) for r in self.non_dealer_ranks),
            sorted(int(r) for r in self.dealer_ranks),
        ]
        self._turn = NON_DEALER  # the non-dealer always leads
        self._last_player = None
        self._done = False
        # who has been unable to play during the current count. Part of the position, and the
        # single most informative thing either player learns during a hand — a go bounds every
        # card the other holds — so §6.3's information-set key needs it.
        self._said_go = [False, False]
        #: `_advance` already computes the acting seat's legal plays; caching lets the caller
        #: reuse that instead of recomputing it immediately afterwards.
        self._legal_cache = None
        self._advance()

    # ---------------------------------------------------------------- queries

    @property
    def to_act(self) -> int:
        return self._turn

    @property
    def is_done(self) -> bool:
        return self._done

    def legal_plays(self) -> list[int]:
        """Distinct ranks the acting seat may play without busting 31."""
        if self._legal_cache is None:
            self._legal_cache = self._legal_for(self._turn)
        return self._legal_cache

    def _legal_for(self, seat: int) -> list[int]:
        # `hands[seat]` is kept sorted, so distinctness is a neighbour check — no set, no sort.
        # This runs about three times per card played, so the constant factor matters.
        headroom = MAX_COUNT - self.count
        legal: list[int] = []
        for rank in self.hands[seat]:
            if RANK_VALUES[rank] <= headroom and (not legal or legal[-1] != rank):
                legal.append(rank)
        return legal

    def said_go(self, seat: int) -> bool:
        """Has `seat` been unable to play since the last reset?"""
        return self._said_go[seat]

    def _cards_remain(self) -> bool:
        return bool(self.hands[NON_DEALER] or self.hands[DEALER])

    # ---------------------------------------------------------------- transitions

    def play(self, rank: int) -> int:
        """Play one card for the acting seat. Returns the points it scored."""
        if self._done:
            raise ValueError('hand is already finished')

        rank = int(rank)
        seat = self._turn
        if rank not in self._legal_for(seat):
            raise ValueError(
                f'seat {seat} cannot play rank {rank} at count {self.count}; '
                f'legal plays are {self._legal_for(seat)}'
            )

        self.hands[seat].remove(rank)
        self._legal_cache = None
        self.count += RANK_VALUES[rank]
        self.pile.append(rank)

        scored = score_play(self.pile, self.count)
        if scored:
            self._award(seat, scored, PegReason.PLAY)
        self._last_player = seat
        if self.track_history:
            # recorded before any reset below, so the count shown is the one this card made
            self.history.append(PegPlay(
                seat=seat, rank=rank, count_after=self.count, points=scored,
                reason=PegReason.PLAY if scored else None,
                starts_count=len(self.pile) == 1,
            ))

        if self.count == MAX_COUNT:
            # 31 scores 2 and resets; no go or last-card point is also due
            if not self._cards_remain():
                self.closed_on_thirty_one = True
            self._reset_count()

        self._turn = 1 - seat
        self._advance()
        return scored

    def _advance(self):
        """Run forward until the acting seat has a legal play, or the hand is over."""
        while True:
            if not self._cards_remain():
                # 1 for the last card, unless the hand closed on 31
                if self._last_player is not None:
                    self._award_no_card(self._last_player, PegReason.LAST_CARD)
                    self._last_player = None
                self._done = True
                return

            legal = self._legal_for(self._turn)
            if legal:
                self._legal_cache = legal
                return

            self._said_go[self._turn] = True
            other = 1 - self._turn
            opponent_legal = self._legal_for(other)
            if opponent_legal:
                # the acting seat says go; the opponent plays on while able
                self._turn = other
                self._legal_cache = opponent_legal
                return

            # neither can play: 1 for the go, then the seat that did not play last leads
            if self._last_player is not None:
                self._award_no_card(self._last_player, PegReason.GO)
                self._turn = 1 - self._last_player
            self._reset_count()

    def _reset_count(self):
        self.count = 0
        self.pile = []
        self._last_player = None
        self._said_go = [False, False]
        self._legal_cache = None

    def _award(self, seat: int, points: int, reason: PegReason):
        self.points[seat] += points
        self.events.append(PegEvent(seat=seat, points=points, reason=reason))

    def _award_no_card(self, seat: int, reason: PegReason):
        """A go or last-card point: one point, no card played, recorded in the history too."""
        self._award(seat, 1, reason)
        if self.track_history:
            self.history.append(PegPlay(seat=seat, rank=None, count_after=self.count, points=1,
                                        reason=reason, starts_count=False))

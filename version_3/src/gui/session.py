"""
Headless game state for the interface (DESIGN.md §12.1, §12.4).

§12.1's one architectural rule: **the GUI contains no game logic.** Everything here drives
`game/driver.py` through the same `Player` protocol the bots and §11's ladder use, so
spectating, playing and benchmarking cannot drift apart in their understanding of the rules.
The renderers in `terminal.py` and `tk_app.py` are views over this module and hold no state of
their own.

The device that makes goal 4 cheap is `ReviewingPlayer`. It wraps *any* player — bot, human,
random — asks the advisors to price the position, records the review, and then delegates the
actual decision untouched. So a review record exists for every decision whether or not anyone
is looking at it (§12.2), spectating a bot game produces the same analysis as playing one, and
the driver needs no knowledge that review exists.
"""
from dataclasses import dataclass, field

import numpy as np

from version_3.src.core import cards, tables
from version_3.src.core.seats import DEALER, NON_DEALER, SEAT_NAMES, other
from version_3.src.game import driver
from version_3.src.game import log as log_module
from version_3.src.game.player import DiscardContext, PlayContext
from version_3.src.stage1_discard import nodes as nodes_module
from version_3.src.stage1_discard import serving
from version_3.src.stage1_discard import solver as solver_module
from version_3.src.stage2_pegging import policy as policy_module
from version_3.src.gui.review import (DiscardAdvisor, GameReview, HandSummary, MoveReview,
                                      PeggingAdvisor, Severity)


class ReviewingPlayer:
    """
    Any player, plus a review record per decision.

    Delegation is total: the wrapped player's choice is returned unchanged, so wrapping can
    never alter the course of a game. That matters for trusting the numbers — the review is an
    observation of play, not a participant in it.
    """

    def __init__(self, player, advisors: 'Advisors', log: GameReview, name: str = None,
                 hand_no: int = None, seat: int = None):
        #: the *board seat* this player occupies, which is fixed while the deal alternates.
        #: The advisors cannot know it: a `PlayContext` exposes `hand.to_act`, which is the
        #: pegging **role**, so a review built from the context alone is tagged by role and
        #: every "this player's mistakes" filter silently returns both players' moves in one
        #: role instead. This wrapper is the only thing that knows which seat it is speaking
        #: for, so it is what stamps the review.
        self.seat = seat
        self.player = player
        self.advisors = advisors
        self.log = log
        self.name = name or getattr(player, 'name', player.__class__.__name__)
        #: `None` means count hands as they go by; a number pins every review to that hand,
        #: which is what a single-hand replay wants since the log already knows the number.
        self.fixed_hand_no = hand_no
        self.hand_no = 0 if hand_no is None else hand_no
        self._hands_seen = 0

    def discard(self, context: DiscardContext) -> tuple[int, int]:
        # exactly one discard per player per hand, so this is the hand boundary the driver
        # never has to announce. `play_game` runs the whole game internally, so a counter set
        # from outside would stamp every hand of it as hand zero.
        if self.fixed_hand_no is None:
            self.hand_no = self._hands_seen
            self._hands_seen += 1
        chosen = self.player.discard(context)
        review = self.advisors.review_discard(context, chosen, self.hand_no)
        if review is not None:
            self.log.record(self._stamp(review))
        return chosen

    def play(self, context: PlayContext) -> int:
        chosen = self.player.play(context)
        review = self.advisors.review_play(context, chosen, self.hand_no)
        if review is not None:
            self.log.record(self._stamp(review))
        return chosen

    def _stamp(self, review: MoveReview) -> MoveReview:
        """Replace the advisor's role-derived seat with the seat actually being played."""
        if self.seat is not None:
            review.seat = self.seat
        return review


@dataclass
class Advisors:
    """
    Whatever analysis is available. Both halves are optional so the GUI degrades rather than
    fails when a model has not been built — spectating with no tables is still useful, and a
    missing advisor simply produces no review for that decision type.
    """
    discard: DiscardAdvisor = None
    pegging: PeggingAdvisor = None

    def review_discard(self, context, chosen, hand_no: int) -> MoveReview:
        if self.discard is None:
            return None
        return self.discard.review(context, chosen, hand_no)

    def review_play(self, context, chosen: int, hand_no: int) -> MoveReview:
        if self.pegging is None:
            return None
        return self.pegging.review(context, chosen, hand_no)

    @property
    def any(self) -> bool:
        return self.discard is not None or self.pegging is not None


def load_advisors(model: str = None, verbose: bool = False) -> Advisors:
    """
    Build the advisors from stored artefacts, skipping whatever is absent.

    Nothing here is loaded until it is asked for: `load_nodes` is what costs 143 MB, not the
    import of the module that defines it, so a renderer that only replays a logged hand pays
    nothing by having these at the top of the file.
    """
    model = model or tables.DEFAULT_MODEL
    directory = tables.model_dir(model)
    discard = pegging = None

    solution_path = directory / solver_module.SOLUTION_NAME
    if nodes_module.CACHE.exists() and solution_path.exists():
        nodes = nodes_module.load_nodes(verbose=verbose)
        solution = solver_module.load_solution(solution_path)

        # a seat is priced against the *other* seat's discard distribution (§2.4.2); reversing
        # this silently prices every hand against the wrong opponent and still looks plausible
        opponent_dists = solution['discard_dist'][::-1]

        peg_ev = None
        peg_ev_path = directory / 'peg_ev.npz'
        if peg_ev_path.exists():
            with np.load(peg_ev_path) as data:
                peg_ev = data['values']

        discard = DiscardAdvisor(serving.DiscardServer(
            nodes, opponent_dists, peg_ev, discard_weights=solution['discard_weights'],
        ))

    policy_path = directory / policy_module.CACHE_NAME
    if policy_path.exists():
        loaded = policy_module.load_policy(policy_path)
        # a policy that can play but not price its options is usable in a game and useless for
        # review; that is a reason to show no pegging advice, not to refuse to start (§12.4)
        pegging = (PeggingAdvisor(loaded)
                   if isinstance(loaded, policy_module.ValuedPolicy) else None)

    return Advisors(discard=discard, pegging=pegging)


# --------------------------------------------------------------------------------------
# a session: one game, reviewed
# --------------------------------------------------------------------------------------

@dataclass
class Session:
    """
    One game between two players, with every decision reviewed.

    `players` is keyed by seat. Seats are fixed and the deal alternates — §12.1 spends a
    paragraph on why conflating those two is the bug that keeps coming back, and the ladder's
    history bears it out, so the session never derives one from the other.
    """
    players: dict
    advisors: Advisors
    rng: np.random.Generator
    target: int = driver.TARGET
    first_dealer: int = DEALER
    review: GameReview = field(default_factory=GameReview)
    game_log: log_module.GameLog = None
    result: driver.GameResult = None
    #: on by default here and nowhere else: the interface is the thing that wants the whole
    #: pegging history, and it is the one caller not playing millions of hands (§12.2)
    track_history: bool = True
    #: `on_hand(result, board)` — fires between hands, for the per-hand summary
    on_hand: object = None

    def _wrapped(self) -> dict:
        return {seat: ReviewingPlayer(player, self.advisors, self.review, seat=seat)
                for seat, player in self.players.items()}

    def play(self) -> driver.GameResult:
        """Play the whole game. Reviews accumulate in `self.review`."""
        wrapped = self._wrapped()
        self.result = driver.play_game(
            wrapped, self.rng, first_dealer=self.first_dealer, target=self.target,
            game_log=self.game_log, track_history=self.track_history, on_hand=self.on_hand,
        )
        return self.result

    def play_hand(self, dealt=None, dealer: int = None, board: driver.Board = None,
                  hand_no: int = 0):
        """One hand, for a renderer that wants to step rather than run to completion."""
        board = board if board is not None else driver.Board(target=self.target)
        dealer = self.first_dealer if dealer is None else dealer
        wrapped = {seat: ReviewingPlayer(player, self.advisors, self.review,
                                         hand_no=hand_no, seat=seat)
                   for seat, player in self.players.items()}
        return driver.play_hand(wrapped, dealer, dealt or driver.deal(self.rng), board,
                                self.game_log, track_history=self.track_history)

    def summary(self) -> str:
        lines = []
        if self.result is not None:
            winner = self.result.winner
            lines.append(
                f'{self.name_of(winner)} wins {self.result.scores[winner]}–'
                f'{self.result.scores[1 - winner]} in {len(self.result.hands)} hands'
            )
        for seat in (NON_DEALER, DEALER):
            if self.review.for_seat(seat):
                lines.append(self.review.describe(seat))
        return '\n'.join(lines)

    def name_of(self, seat: int) -> str:
        player = self.players[seat]
        return getattr(player, 'name', SEAT_NAMES[seat])


# --------------------------------------------------------------------------------------
# replay from §11.5's log
# --------------------------------------------------------------------------------------

@dataclass
class ReplayedHand:
    """A logged hand, re-derived and re-priced (§12.4)."""
    record: np.void
    result: driver.HandResult
    review: GameReview

    @property
    def dealer(self) -> int:
        return int(self.record['dealer_seat'])

    @property
    def summary(self) -> HandSummary:
        """The one object that describes this hand: points, cards, pegging and reviews."""
        return HandSummary.of(self.result, reviews=self.review.moves)

    def describe(self) -> str:
        dealer_six, pone_six, starter = self.result.dealt
        # `dealt` is indexed by *role* and `keeps` by *seat*; indexing one with the other
        # prints a hand next to four cards it does not contain (§12.1's recurring trap)
        dealer_seat = self.dealer
        lines = [
            f'game {int(self.record["game_id"])} hand {int(self.record["hand_no"])}: '
            f'dealer is seat {dealer_seat}, cut {cards.format_cards([starter])}',
            f'  dealer     {cards.format_cards(dealer_six)} -> '
            f'keeps {cards.format_cards(self.result.keeps[dealer_seat])}',
            f'  non-dealer {cards.format_cards(pone_six)} -> '
            f'keeps {cards.format_cards(self.result.keeps[other(dealer_seat)])}',
            f'  scored seat 0 {self.result.points[0]} – seat 1 {self.result.points[1]}',
        ]
        for seat in (NON_DEALER, DEALER):
            if self.review.for_seat(seat):
                lines.append('  ' + self.review.describe(seat).replace('\n', '\n  '))
        return '\n'.join(lines)


def replay(record: np.void, advisors: Advisors, target: int = driver.TARGET) -> ReplayedHand:
    """
    Pull one logged hand back up with the EV surface attached (§12.4).

    The log stores decisions, not reasons. The replay therefore re-drives the *same* driver with
    the same replay seats §11.5 already defines, wrapped so an observer prices every position —
    the decisions come from the record, the analysis is new. Reusing `driver.replay_hand`'s
    hook rather than scripting the players here is deliberate: a second replay implementation
    would eventually disagree with the first, and the disagreement would look like a solver bug.
    """
    review = GameReview()
    if not advisors.any:
        return ReplayedHand(record, driver.replay_hand(record, target=target), review)

    hand_no = int(record['hand_no'])

    def wrap(seat, player):
        return ReviewingPlayer(player, advisors, review, hand_no=hand_no, seat=seat)

    result = driver.replay_hand(record, target=target, wrap=wrap)
    return ReplayedHand(record, result, review)


def replay_all(rows, advisors: Advisors, limit: int = None):
    """Every logged hand in `rows`, re-priced. Lazy, since a part file holds ~100k of them."""
    for index, record in enumerate(rows):
        if limit is not None and index >= limit:
            return
        yield replay(record, advisors)


def worst_moves(rows, advisors: Advisors, limit: int = 10, seat: int = None):
    """
    The biggest EV giveaways in a logged corpus (§12.4).

    This is the debugging use §11.5 was sized for: after 100k games, the interesting rows are
    not the average ones but the handful where a bot did something the solver rates as a clear
    error. Sub-noise regrets are dropped rather than ranked (§12.3), and the ranking is by
    `confident_regret` — over a corpus this large the raw maximum is always an unvisited key.
    """
    found = []
    for replayed in replay_all(rows, advisors):
        for move in replayed.review.moves:
            if seat is not None and move.seat != seat:
                continue
            if move.severity is not Severity.FINE:
                found.append((move, replayed))
    found.sort(key=lambda pair: pair[0].confident_regret, reverse=True)
    return found[:limit]

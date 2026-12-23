"""
The mirrored-deal ladder harness (DESIGN.md §11).

Two things this exists to get right, both of which a naive harness gets wrong:

**Mirrored deals.** Every deal is played twice with the seats swapped, so both bots hold both
hands. That cancels the dealer's structural advantage and the quality of the cards at once, and
turns the comparison into a *paired* one — the statistic is the per-deal difference, whose
variance is a fraction of either bot's own.

**Per-seat reporting.** The dealer is worth more than a point a hand on its own, so a number
averaged over both seats hides most of what you want to see (§11.2). Points are also split by
where they came from — hand, crib, his heels, pegging — because "v3 beats (a)" is only
interesting alongside *which* part of the game produced the gap.
"""
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from version_3.src.core.seats import DEALER, NON_DEALER, SEAT_NAMES, SEATS
from version_3.src.game import driver
from version_3.src.game import log as log_module

#: a hand is scored on its own, so the board must not end the game part-way through one
UNREACHABLE = 10_000


@dataclass
class LadderResult:
    """One pairing, measured on mirrored deals."""
    contender: str
    baseline: str
    deals: int
    #: [bot][seat] -> mean points per hand
    points: np.ndarray
    #: [bot][reason] -> mean points per hand
    by_source: dict
    #: per-deal paired differences, contender minus baseline
    paired: np.ndarray
    paired_by_seat: dict

    @property
    def margin(self) -> float:
        return float(self.paired.mean())

    @property
    def stderr(self) -> float:
        return float(self.paired.std(ddof=1) / math.sqrt(len(self.paired)))

    def seat_margin(self, seat: int) -> tuple[float, float]:
        """
        The contender's margin in the hands where it held `seat`.

        Mostly the *dealer's advantage*, not skill: whoever deals outscores the other by six
        points a hand whatever they do. Useful as a check that mirroring is working — the two
        seats should come out near-equal and opposite — but `role_margin` is what says who
        played better.
        """
        values = self.paired_by_seat[seat]
        return float(values.mean()), float(values.std(ddof=1) / math.sqrt(len(values)))

    def role_margin(self, seat: int) -> float:
        """
        How much more the contender scores than the baseline *in the same seat*.

        This is the per-seat number §11.2 asks for. Both bots hold each seat equally often under
        mirroring, so comparing like with like strips out the dealer advantage and leaves the
        difference in play.
        """
        return float(self.points[0, seat] - self.points[1, seat])

    def describe(self) -> str:
        lines = [
            f'{self.contender} vs {self.baseline}   {self.deals:,} mirrored deals '
            f'({2 * self.deals:,} hands)',
            f'  margin {self.margin:+.4f} +/- {self.stderr:.4f} points/hand',
        ]
        for seat in SEATS:
            lines.append(
                f'    in the {SEAT_NAMES[seat]:<11s} seat {self.role_margin(seat):+.4f}'
                f'   ({self.points[0, seat]:.3f} vs {self.points[1, seat]:.3f} pts/hand)')
        lines.append(
            f'  points/hand   {self.contender}: '
            + '  '.join(f'{SEAT_NAMES[s]} {self.points[0, s]:.3f}' for s in SEATS)
        )
        lines.append(
            f'  {"":13s} {self.baseline}: '
            + '  '.join(f'{SEAT_NAMES[s]} {self.points[1, s]:.3f}' for s in SEATS)
        )
        for index, name in enumerate((self.contender, self.baseline)):
            parts = '  '.join(
                f'{reason} {self.by_source[index].get(reason, 0.0):.3f}'
                for reason in (driver.SHOW, driver.CRIB, driver.PEG, driver.HEELS)
            )
            lines.append(f'  by source     {name}: {parts}')
        return '\n'.join(lines)


#: the contender and baseline occupy *fixed seats*; what alternates is which of them deals.
#: Conflating the two puts the contender in the dealer's chair in both orientations, which
#: hands it the crib every hand and makes the margin meaningless — the symptom is a baseline
#: that never scores a crib point and identical margins in both seats.
CONTENDER_SEAT, BASELINE_SEAT = NON_DEALER, DEALER


def _score_one(contender, baseline, dealt, contender_deals: bool):
    """One hand from a fixed deal, with the deal given to the stated side."""
    players = {CONTENDER_SEAT: contender, BASELINE_SEAT: baseline}
    dealer = CONTENDER_SEAT if contender_deals else BASELINE_SEAT

    board = driver.Board(target=UNREACHABLE)
    driver.play_hand(players, dealer, dealt, board)

    points = {0: 0.0, 1: 0.0}          # 0 = contender, 1 = baseline
    sources = defaultdict(float)
    for seat, gained, reason in board.events:
        who = 0 if seat == CONTENDER_SEAT else 1
        points[who] += gained
        sources[(who, reason)] += gained
    return points, sources


def run_ladder(contender, baseline, deals: int, rng: np.random.Generator) -> LadderResult:
    """
    Play `deals` deals twice each: once with the contender dealing, once with the baseline.

    Both orientations use the *same cards*, which is what makes the difference paired, and each
    bot holds the dealer's seat exactly once per deal, which is what cancels its advantage.
    """
    points = np.zeros((2, 2))                       # [bot][role]
    by_source = [defaultdict(float), defaultdict(float)]
    paired = np.zeros(deals)
    paired_by_seat = {seat: np.zeros(deals) for seat in SEATS}

    for index in range(deals):
        dealt = driver.deal(rng)
        totals = {0: 0.0, 1: 0.0}
        for contender_deals in (True, False):
            hand_points, sources = _score_one(contender, baseline, dealt, contender_deals)
            for who in (0, 1):
                # the contender holds the dealer's role exactly when it dealt this orientation
                role = DEALER if (who == 0) == contender_deals else NON_DEALER
                points[who, role] += hand_points[who]
                totals[who] += hand_points[who]
            for (who, reason), gained in sources.items():
                by_source[who][reason] += gained
            role = DEALER if contender_deals else NON_DEALER
            paired_by_seat[role][index] = hand_points[0] - hand_points[1]
        paired[index] = (totals[0] - totals[1]) / 2.0

    return LadderResult(
        contender=getattr(contender, 'name', 'contender'),
        baseline=getattr(baseline, 'name', 'baseline'),
        deals=deals,
        points=points / deals,
        by_source=[{k: v / (2 * deals) for k, v in source.items()} for source in by_source],
        paired=paired,
        paired_by_seat=paired_by_seat,
    )


@dataclass
class GameLadderResult:
    """
    Win rate over full games, split by who held the first deal.

    The split is not decoration. Cribbage's first-deal advantage is worth about eleven points of
    win rate between equal players — most games end on an odd number of hands, so whoever deals
    first gets an extra crib — and it is comparable in size to the edge any of these bots has
    over another. Reporting one blended number would let a bot look strong because it dealt
    first, which is exactly what an earlier version of this harness did by tying the contender's
    seat and the first deal to the same parity.
    """
    contender: str
    baseline: str
    wins_dealing: int
    games_dealing: int
    wins_receiving: int
    games_receiving: int
    skunks: int
    double_skunks: int

    @property
    def games(self) -> int:
        return self.games_dealing + self.games_receiving

    @property
    def wins(self) -> int:
        return self.wins_dealing + self.wins_receiving

    @staticmethod
    def _rate(wins: int, games: int) -> tuple[float, float]:
        rate = wins / max(games, 1)
        return rate, math.sqrt(max(rate * (1 - rate), 1e-12) / max(games, 1))

    @property
    def win_rate(self) -> float:
        return self._rate(self.wins, self.games)[0]

    @property
    def stderr(self) -> float:
        return self._rate(self.wins, self.games)[1]

    @property
    def dealing(self) -> tuple[float, float]:
        """Win rate in the games where the contender had the first deal."""
        return self._rate(self.wins_dealing, self.games_dealing)

    @property
    def receiving(self) -> tuple[float, float]:
        """Win rate in the games where the opponent had it."""
        return self._rate(self.wins_receiving, self.games_receiving)

    def describe(self) -> str:
        dealing, dealing_error = self.dealing
        receiving, receiving_error = self.receiving
        return (
            f'{self.contender} vs {self.baseline}   {self.games:,} games'
            f'\n  overall {self.win_rate:6.1%} +/- {self.stderr:.1%}'
            f'   with the first deal {dealing:6.1%} +/- {dealing_error:.1%}'
            f'   without it {receiving:6.1%} +/- {receiving_error:.1%}'
            f'\n  skunks {self.skunks / self.games:.1%}   '
            f'double {self.double_skunks / self.games:.2%}'
        )


def run_game_ladder(contender, baseline, games: int, rng: np.random.Generator,
                    game_log: log_module.GameLog = None) -> GameLadderResult:
    """
    Win rate over full 121-point games, alternating the first deal.

    Secondary to points per hand, and §11.2 says why: we optimize expected points and ignore the
    endgame entirely (§9.4.10), so a per-hand edge will not translate proportionally into wins.

    The contender keeps a fixed seat and the *first deal* alternates, which are two different
    things — tying them together hands the contender the first deal in every game and inflates
    its win rate by the advantage that carries.

    Pass `game_log` to record every hand in §11.5's format. This is the ladder's reason for
    existing at that scale: §11.3's win-rate arithmetic wants ~100,000 games to resolve ±0.3%,
    which is far more than can be re-derived on demand, so the run that pays for them should be
    the run that keeps them.
    """
    tally = {True: [0, 0], False: [0, 0]}      # contender dealt first -> [wins, games]
    skunks = doubles = 0

    for index in range(games):
        contender_deals_first = index % 2 == 0
        players = {CONTENDER_SEAT: contender, BASELINE_SEAT: baseline}
        first_dealer = CONTENDER_SEAT if contender_deals_first else BASELINE_SEAT
        result = driver.play_game(players, rng, first_dealer=first_dealer, game_id=index,
                                  game_log=game_log)

        tally[contender_deals_first][1] += 1
        if result.winner == CONTENDER_SEAT:
            tally[contender_deals_first][0] += 1
            skunks += result.skunk
            doubles += result.double_skunk

    return GameLadderResult(
        contender=getattr(contender, 'name', 'contender'),
        baseline=getattr(baseline, 'name', 'baseline'),
        wins_dealing=tally[True][0], games_dealing=tally[True][1],
        wins_receiving=tally[False][0], games_receiving=tally[False][1],
        skunks=skunks, double_skunks=doubles,
    )

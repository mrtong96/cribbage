"""
Measuring at a board, not only from nil-nil (DESIGN.md §9.6).

**New in version_5, and not optional.** A full-game ladder cannot resolve a claim about a thin
region of the lattice at *any* pair count, because the region is almost never visited: a game passes
about 9.0 hand boundaries and the top three boards hold 0.05% of them, so one game in roughly 215
touches the corner at all. version_4's first attempt at measuring its board-aware rung was
unmeasurable for exactly this reason and had to be redesigned.

The fix is to start the game at a board. §9.2's differencing then applies to a board instead of to a
game, and it differences a different thing:

  * §9.2 pairs **two bots against each other** and swaps who deals;
  * here one seat is the thing under test, the opponent is **held fixed**, and the deck is shared
    between the two arms. The observation is whether swapping that one policy changed the outcome
    of that one deal.

Near the target this is exact and cheap, because a game started at a total of 239 or above is a
single hand (§3.4, with §7.7's caveat on where that is a rule and where it is a measurement).

**The control is the cheapest available statement that the harness is unbiased**, and it is worth
running before any claim rather than after a surprising one: a policy played against itself across a
set of boards that symmetry says are equivalent must return exactly one half. version_4 pooled to
0.4997 over six cells.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from version_5.src.game import driver
from version_5.src.ladder.rate import _normal
from version_5.src.rules.seats import Player, Seat, seating
from version_5.src.rules.size import STANDARD, Size


@dataclass(frozen=True, slots=True)
class Comparison:
    """
    One policy against another **in the same seat at one board**, paired on the deck.

    `edge` is the difference in win rate, which is the quantity §9.6 reports and version_4 measured
    at +0.098 at the corner. `discordant` is the share of deals where the swap changed the result --
    the only ones carrying information, and the figure that says whether a null edge means "the same
    policy" or merely "too few deals".
    """

    board: tuple[int, int]
    seat: Seat
    hero: str
    other: str
    against: str
    trials: int
    edge: float
    error: float
    discordant: int
    hero_wins: int
    other_wins: int

    @property
    def los(self) -> float:
        """The probability that `hero` is genuinely better than `other` here."""
        if self.error <= 0.0:
            return 1.0 if self.edge > 0.0 else (0.0 if self.edge < 0.0 else 0.5)
        return _normal(self.edge / self.error)

    def __repr__(self) -> str:
        return (f'<{self.hero} vs {self.other} as {self.seat.name} at {self.board} '
                f'against {self.against}: {self.edge:+.4f} +/- {self.error:.4f}, '
                f'{self.discordant / max(self.trials, 1):.1%} discordant, LOS {self.los:.4f}>')


def _seated(hero, villain, seat: Seat):
    """
    Players and a first dealer that put `hero` in `seat`.

    Through `seating`, which is the one place `Seat` and `Player` meet -- getting this join wrong
    is §4.3's seat/role confusion, and here it would silently measure the opposite seat.
    """
    dealer = Player.FIRST if seat is Seat.DEALER else Player.SECOND
    who = seating(dealer)
    return {who[seat]: hero, who[seat.other]: villain}, dealer


def compare(hero, other, against, board: tuple[int, int], seat: Seat = Seat.PONE,
            trials: int = 1000, seed: int = 0, size: Size = STANDARD,
            report=None) -> Comparison:
    """
    Swap one seat's policy at one board, against a fixed opponent, on a shared deck.

    `hero`, `other` and `against` are `(name, player)`. `hero` and `other` take turns in `seat`;
    `against` sits opposite in both arms and is reseeded identically for each, so the *only*
    difference between the two games of a trial is the policy under test.

    Paired, so what is reported is the mean of a per-deal difference rather than the difference of
    two means -- which is what makes the deck's variance cancel instead of being averaged down.
    """
    (hero_name, one), (other_name, two), (against_name, foe) = hero, other, against
    opening = {Player.FIRST: 0, Player.SECOND: 0}
    steps = []
    wins = [0, 0]

    for at in range(trials):
        seed_at = seed + at
        got = []
        for arm, player in enumerate((one, two)):
            player.reseed(seed_at)
            # the opponent is reseeded to the *same* stream in both arms, so it is not merely the
            # same policy but the same draws -- otherwise the comparison carries its noise too
            foe.reseed(seed_at + 7_919)
            players, dealer = _seated(player, foe, seat)
            placed = dict(opening)
            for slot, who in seating(dealer).items():
                placed[who] = board[0] if slot is Seat.PONE else board[1]
            record = driver.play_game(players, size=size, first_dealer=dealer,
                                      opening=placed, seed=seed_at)
            won = 1.0 if record.winner is seating(dealer)[seat] else 0.0
            wins[arm] += int(won)
            got.append(won)
        steps.append(got[0] - got[1])
        if report is not None and (at + 1) % max(1, trials // 10) == 0:
            report(at + 1, trials, float(np.mean(steps)))

    steps = np.array(steps)
    error = float(steps.std(ddof=1) / math.sqrt(len(steps))) if len(steps) > 1 else 0.0
    return Comparison(tuple(board), seat, hero_name, other_name, against_name, trials,
                      float(steps.mean()), error, int(np.count_nonzero(steps)),
                      wins[0], wins[1], )


@dataclass(frozen=True, slots=True)
class Control:
    """What a policy scores against itself where symmetry says it must be one half."""

    boards: tuple
    trials: int
    rate: float
    error: float

    @property
    def bias(self) -> float:
        return self.rate - 0.5

    @property
    def clean(self) -> bool:
        """Whether the deviation from a half is inside two standard errors of it."""
        return abs(self.bias) <= 2.0 * self.error if self.error > 0 else self.bias == 0.0

    def __repr__(self) -> str:
        return (f'<control over {len(self.boards)} board(s), {self.trials:,} games: '
                f'{self.rate:.4f} ({self.bias:+.4f} +/- {self.error:.4f})'
                f'{"" if self.clean else "  -- BIASED"}>')


def control(rung, boards, trials: int = 1000, seed: int = 0, size: Size = STANDARD,
            report=None) -> Control:
    """
    A policy against itself, over configurations symmetry says are equivalent. **Must return 0.5.**

    **The symmetry has to cover the seat, not only the scores**, and getting that wrong is how this
    check reports a bias that is really a fact about cribbage. A set of boards closed under swapping
    the two scores is *not* enough: seat one player as the pone throughout and the pone/dealer gap
    survives the pooling, which at `(120, 120)` is the difference between 0.33 and 0.67 and reads as
    a catastrophically biased harness.

    So each trial plays **both** configurations of one deal -- `(p, d)` with the first player
    dealing, and `(d, p)` with the second -- which are the same game with the two players
    relabelled. Pooling them is exactly a half by construction, whatever the board is worth to
    either seat, so any deviation is the driver, the seating join or the seeding and nothing else.

    This is the check worth institutionalising from version_4: it is cheap, it needs no second
    policy, and a harness that fails it makes every other number on this page meaningless.
    """
    got = []
    for at in range(trials):
        board = boards[at % len(boards)]
        for dealer in (Player.FIRST, Player.SECOND):
            one, two = rung.player(seed + at), rung.player(seed + at + 104_729)
            who = seating(dealer)
            placed = {who[Seat.PONE]: board[0], who[Seat.DEALER]: board[1]}
            record = driver.play_game({Player.FIRST: one, Player.SECOND: two}, size=size,
                                      first_dealer=dealer, opening=placed, seed=seed + at)
            got.append(1.0 if record.winner is Player.FIRST else 0.0)
        if report is not None and (at + 1) % max(1, trials // 10) == 0:
            report(at + 1, trials, float(np.mean(got)))

    got = np.array(got)
    error = float(got.std(ddof=1) / math.sqrt(len(got))) if len(got) > 1 else 0.0
    return Control(tuple(tuple(one) for one in boards), len(got), float(got.mean()), error)


def mirrored(total: int, size: Size = STANDARD) -> tuple:
    """
    The boards on one diagonal, which are a symmetric set by construction.

    `s_h + s_v = total` is closed under swapping the two scores, so a policy played against itself
    across the whole diagonal must score a half -- whatever the diagonal is worth to either seat.
    """
    live = size.target
    return tuple((hero, total - hero) for hero in range(live)
                 if 0 <= total - hero < live)

"""
The paired game, which is the unit of observation (DESIGN.md §9.2).

**A single game is mostly a coin flip about who dealt first.** version_3 measured one matchup at
55.1% with the first deal and 44.4% without -- a swing of more than ten points around an overall
49.8%. A rating model fed raw games spends most of its evidence on that, so the ladder plays pairs
and the pair, never the individual game, is the observation.

Three things, and each is a separate decision:

  * **held fixed within a pair**: one deck sequence, consumed hand by hand, so the k-th hand of both
    games comes from identical cards. The games diverge in length once the scores do, which is
    expected -- the shared prefix is where the variance reduction comes from;
  * **swapped**: which bot deals the first hand, and nothing else;
  * **drawn independently**: each bot keeps its own stream. Sharing one across a pair is not well
    defined, because different play sequences consume different amounts of randomness and "the same
    stream" stops meaning anything at the first divergence. So it is seeded, recorded, and allowed
    to differ.

Both large noise sources are therefore differenced away rather than averaged down.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from version_5.src.game import driver
from version_5.src.game.log import GameRecord
from version_5.src.ladder.rate import Series
from version_5.src.rules.seats import Player
from version_5.src.rules.size import STANDARD, Size

#: How a pair's two games are seeded from the pair's own seed. Split rather than reused so that the
#: bots' streams differ between the two games while the *deck* does not (§9.2).
STREAM = 1_000_003


@dataclass(frozen=True, slots=True)
class Pair:
    """
    Two games on one deck with the deal swapped. `score` is the first bot's share.

    Won 2-0, split 1-1 or lost 0-2, and **a split is one game won each** rather than a third kind
    of result (§9.3) -- so this is a number in `{0.0, 0.5, 1.0}` and not a category.
    """

    first: str
    second: str
    score: float
    seed: int
    games: tuple[GameRecord, GameRecord] = ()

    @property
    def split(self) -> bool:
        return self.score == 0.5

    def __repr__(self) -> str:
        got = {0.0: 'lost', 0.5: 'split', 1.0: 'won'}[self.score]
        return f'<pair {self.seed}: {self.first} {got} against {self.second}>'


def play_pair(first, second, seed: int, size: Size = STANDARD,
              opening: dict = None, keep: bool = False) -> Pair:
    """
    One pair: two games, same deck, opposite first deal.

    `first` and `second` are `(name, bot)`. The bots are reseeded per pair rather than rebuilt --
    a head is minutes to solve, and §9.2 asks for a replayable pair, not a fresh object.

    `opening` starts both games from a board (§9.6) and defaults to nil-nil. `keep` returns the
    two `GameRecord`s; a sizing run plays thousands of pairs and wants only the score.
    """
    (first_name, one), (second_name, two) = first, second
    one.reseed(seed * STREAM)
    two.reseed(seed * STREAM + 1)

    players = {Player.FIRST: one, Player.SECOND: two}
    # the *same* seed for both games is what holds the deck fixed; only `first_dealer` differs
    games = tuple(driver.play_game(players, size=size, first_dealer=who,
                                   opening=opening, seed=seed)
                  for who in (Player.FIRST, Player.SECOND))
    score = sum(1.0 for got in games if got.winner is Player.FIRST) / 2.0
    return Pair(first_name, second_name, score, seed, games if keep else ())


def play_series(first, second, pairs: int, seed: int = 0, size: Size = STANDARD,
                opening: dict = None, report=None) -> Series:
    """
    `pairs` pairs of one matchup, as the single observation §9.3 says a series contributes.

    Returns the per-pair scores rather than a tally, because the rating fit needs this series'
    **empirical** variance and a tally cannot supply it -- which is the difference between LOS 0.97
    and LOS 1.000 on a real version_4 series.

    Seeds run `seed, seed + 1, ...`, so a series is reproducible and two series with different
    `seed` share no deck.
    """
    out = []
    for at in range(pairs):
        got = play_pair(first, second, seed + at, size, opening)
        out.append(got.score)
        if report is not None and (at + 1) % max(1, pairs // 10) == 0:
            done = np.array(out)
            report(at + 1, pairs, float(done.mean()))
    return Series(first[0], second[0], tuple(out))


def swapped(first, second, pairs: int, seed: int = 0, size: Size = STANDARD,
            opening: dict = None) -> Series:
    """
    A series and its mirror pooled, for a matchup where the *seat* is the thing under test.

    §9.2 swaps the deal inside a pair, which removes the first-deal advantage. It does not remove
    anything asymmetric about the two *names* -- and at a board like `(119, 120)` the two seats are
    not the same position, so a rung measured only as `first` is measured at one of them. Pooling
    the mirror is what makes the result about the policy rather than about the side it sat on.
    """
    forward = play_series(first, second, pairs, seed, size, opening)
    back = play_series(second, first, pairs, seed + pairs, size, opening)
    return Series(first[0], second[0],
                  forward.scores + tuple(1.0 - one for one in back.scores))

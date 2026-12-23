"""
Paired games (DESIGN.md §11.2.1).

A single game is mostly a coin flip about who dealt first. v3 measured the size of it: one matchup
came out **55.1% with the first deal and 44.4% without**, a swing of more than ten percentage
points around an overall 49.8%. A rating model fed raw games spends most of its evidence on that.

So the ladder plays **pairs**, and the pair — never the individual game — is the observation:

  * **held fixed**: one deck sequence, so the *k*-th hand of both games comes from identical
    cards. Since the seat swaps, a bot plays *both sides* of the same deal;
  * **swapped**: which bot deals the first hand, and nothing else;
  * **separated between the two policies**: each bot draws from its own stream, so a policy
    playing itself does not mirror.

Each bot is **re-seeded identically for both halves** — `seed*2+1` and `seed*2+2` in game one and
again in game two. That is common random numbers across the pair, and it is deliberate only in the
weak sense that it costs nothing: the halves swap seats, so the *k*-th uniform is consumed at a
different decision in each game and the alignment carries no meaning. It introduces no bias — every
draw is fresh for the decision it serves — but it is not the third variance-reduction lever it
might look like, and nothing downstream should treat it as one. The cards and the deal assignment
are the large terms; the bots' own randomness is not.

Both large noise sources are therefore **differenced away** rather than averaged down.

The deck sequence is shared by giving both games the same seed: `deal_from` consumes its generator
once per hand and nothing the players do can change that, so hand *k* is the same thirteen cards
in both games however differently they are played.

A `Series` here is a tally, not a verdict. Turning tallies into ratings and likelihoods is
`elo.py`'s job, and it does that over the **whole field at once** rather than pair by pair.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

from version_4.src.game.driver import GameRecord, play_game
from version_4.src.policy.policy import Policy, bot
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Player as Person


class Outcome(enum.Enum):
    """
    What a pair produced, from the first policy's side.

    A single 121-point game cannot be drawn — someone reaches the target first. A **pair** can, and
    that is the level the rating model consumes, which is why §11.2.2 fits a draw parameter.
    """

    WIN = 'win'
    SPLIT = 'split'
    LOSS = 'loss'

    @property
    def score(self) -> float:
        """1, half, 0 — the usual convention, for anything wanting a scalar."""
        return {'win': 1.0, 'split': 0.5, 'loss': 0.0}[self.value]


@dataclass(frozen=True, slots=True)
class Pair:
    """One paired game: two records and the outcome they add up to."""

    outcome: Outcome
    dealt_first: GameRecord
    dealt_second: GameRecord

    @property
    def hands(self) -> int:
        return self.dealt_first.length + self.dealt_second.length


def play_pair(first: Policy, second: Policy, seed: int, target: int = TARGET) -> Pair:
    """
    Play both halves of one pair and score it from `first`'s side.

    `seed` fixes the deck sequence for both games; the bots are seeded off it so a pair reproduces
    exactly, while the two policies still draw independently of one another.
    """
    def table():
        return {Person.FIRST: bot(first, seed * 2 + 1),
                Person.SECOND: bot(second, seed * 2 + 2)}

    dealt_first = play_game(table(), first_dealer=Person.FIRST, seed=seed, target=target)
    dealt_second = play_game(table(), first_dealer=Person.SECOND, seed=seed, target=target)

    taken = sum(record.winner is Person.FIRST for record in (dealt_first, dealt_second))
    outcome = Outcome.WIN if taken == 2 else Outcome.LOSS if taken == 0 else Outcome.SPLIT
    return Pair(outcome, dealt_first, dealt_second)


@dataclass(frozen=True, slots=True)
class Series:
    """
    Every pair played between two policies, tallied from the first one's side.

    This is the unit `elo.py` fits over. A field does **not** need every pairing played: the
    rating model pools across whatever series exist, so two policies that never met still get a
    likelihood through their common opponents (§11.2.3).
    """

    first: str
    second: str
    wins: int = 0
    splits: int = 0
    losses: int = 0

    @property
    def pairs(self) -> int:
        return self.wins + self.splits + self.losses

    @property
    def decisive(self) -> int:
        """Pairs that went 2-0 either way."""
        return self.wins + self.losses

    @property
    def split_rate(self) -> float:
        return self.splits / self.pairs if self.pairs else 0.0

    @property
    def edge(self) -> float:
        """`P(win) - P(loss)`, the quantity §11.3's pair-count formula is written in."""
        return (self.wins - self.losses) / self.pairs if self.pairs else 0.0

    def __repr__(self) -> str:
        return (f'{self.first} vs {self.second}: {self.wins}-{self.splits}-{self.losses} '
                f'(edge {self.edge:+.3f}, splits {self.split_rate:.0%})')


def play_series(first: Policy, second: Policy, pairs: int,
                seed: int = 0, target: int = TARGET) -> Series:
    """Play `pairs` paired games and tally them, from `first`'s side."""
    tally = {outcome: 0 for outcome in Outcome}
    for index in range(pairs):
        tally[play_pair(first, second, seed=seed * 1_000_003 + index, target=target).outcome] += 1
    return Series(first.name, second.name, wins=tally[Outcome.WIN],
                  splits=tally[Outcome.SPLIT], losses=tally[Outcome.LOSS])

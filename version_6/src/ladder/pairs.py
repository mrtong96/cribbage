"""
The paired game, which is the unit of observation (DESIGN.md §4.6, §9.2, §9.3, §9.6).

**A single game is mostly a coin flip about who dealt first.** version_3 measured one matchup at
55.1% with the first deal and 44.4% without -- a swing of more than ten points around an overall
49.8%. A rating fed raw games spends most of its evidence on that, so the ladder plays pairs and
the pair, never the individual game, is the observation.

Three decisions, each separate:

  * **held fixed within a pair**: one deck seed, so the k-th hand of both games comes from
    identical cards. The games diverge in length once the scores do, which is where the variance
    reduction comes from -- the shared prefix is the part that cancels;
  * **swapped**: which bot deals, and nothing else. The board stays as it is, because it is
    seat-oriented: holding it fixed while the people exchange seats is what "the same game with
    the players relabelled" means (§4.6);
  * **the stream follows the seat, not the person.** Both arms give the dealer's chair one stream
    and the pone's chair another, so a bot meets the same draws whenever it sits in the same
    place. version_5 seeded by person and measured its control at 0.4993 +/- 0.0056; seeding by
    seat makes the same control **exact**, for a mixed rung as much as a deterministic one.

**Nil-nil is not a second mode.** `game/driver.play_game` takes a board, so a measurement from
nothing is the degenerate case of a measurement at a board. That is why version_5's `pairs.py` and
`board.py` are one module here: §9.6 already stated that starting a game at a board is "§9.2's
differencing applied to a board instead of to a game", and then shipped two of everything anyway.

**The control is a matchup, not an apparatus.** A rung against itself must score exactly one half,
because the two arms are one game with the labels exchanged -- so anything but 0.5 is the driver,
the seating join or the seeding, and nothing about cribbage. That needs no `Control` type, no set
of mirrored boards and no second code path: it is `observe` with two instances of one rung, and
§4.6's acceptance is that its score is 0.5 at the first pair rather than after ten thousand.

**What is kept is the per-pair scores and not a tally**, because the rating fit needs this
matchup's empirical variance (§9.3). A tally cannot supply it, which on a real version_4 series was
the difference between a likelihood of superiority of 0.97 and one of 1.000.

**Storing them is `store/artifact`'s job and not a format of this module's own** (§4.6).
version_5 hand-rolled a hundred lines of JSONL for it, and what that bought was a file nobody
could tell was stale: observations taken at one game size pool silently with another's, because a
score of 0.62 looks the same whatever deck produced it. An artifact is keyed to the `Size` and
refuses the wrong one. The ledger's other duties go with it -- merging two runs is adding two
lists now that an observation is immutable and self-describing, and the seed to continue from is
a property of the observation rather than a table somebody maintains.
"""
import math
from dataclasses import dataclass

import numpy as np

from version_6.src.game import driver
from version_6.src.rules.seats import Player
from version_6.src.rules.size import Size
from version_6.src.store import artifact

#: how a pair's seed becomes the two chairs' streams. Spread so that neighbouring pair seeds do
#: not hand one chair the stream its neighbour just used
STREAM = 1_000_003

#: bumped whenever the stored shape changes. It rides in the artifact's generator rather than in a
#: field of its own, so an old file is refused by the check that is already there
PACKING = 1
_GENERATOR = f'ladder.pairs/{PACKING}'


@dataclass(frozen=True, slots=True)
class Observation:
    """
    One matchup at one board, as the per-pair scores it produced.

    `scores` holds the **first** bot's share of each pair: won 2-0, split 1-1 or lost 0-2, and a
    split is one game won each rather than a third kind of result (§9.3). So each entry is a
    number in `{0.0, 0.5, 1.0}` and the mean of them is a win rate over games, which is what lets
    the rating be plain Bradley-Terry on the score with nothing to convert.
    """

    first: str
    second: str
    board: tuple
    scores: tuple
    seed: int

    @property
    def pairs(self) -> int:
        """How many pairs were played."""
        return len(self.scores)

    @property
    def decisive(self) -> int:
        """
        How many pairs were not splits.

        **The number a budget is set by** (§9.6). A split cancels from the numerator and the
        denominator both, and two strong bots split most of what they play -- version_4 measured
        82% for a one-ply bot against itself -- so a run sized by pairs played is sized by the
        wrong number entirely.
        """
        return sum(1 for one in self.scores if one != 0.5)

    @property
    def split_rate(self) -> float:
        """The share of pairs that said nothing, which is what a budget is sized against."""
        return 1.0 - self.decisive / self.pairs if self.pairs else 0.0

    @property
    def score(self) -> float:
        """The first bot's expected score over pairs, which is its win rate over games."""
        return float(np.mean(self.scores)) if self.scores else 0.5

    @property
    def error(self) -> float:
        """
        The standard error of `score`, from this matchup's **own** spread rather than a model.

        That weighting is the load-bearing part and not a refinement (§9.3). Two strong bots split
        most of their pairs and a split carries no information about which is better, so assuming
        binomial variance would read 16,000 pairs as 16,000 coin flips of variance 0.25 when
        13,498 of them scored exactly 0.5 -- on a real version_4 series, the difference between a
        likelihood of superiority of 0.97 and one of 1.000.

        **Floored at what one more decisive pair would move the mean by.** A matchup whose pairs
        all scored alike has an empirical variance of exactly zero and would otherwise claim
        infinite precision -- most easily by splitting every pair, which is both the case §9.3 is
        about and what the symmetry control does by construction. Fewer than two pairs is not a
        spread at all, so it reports the widest error there is rather than the narrowest.
        """
        if self.pairs < 2:
            return 0.5
        got = float(np.std(self.scores, ddof=1) / math.sqrt(self.pairs))
        return max(got, 0.5 / self.pairs)

    @property
    def next_seed(self) -> int:
        """
        The seed to continue this matchup from, so more pairs are new decks and not the same ones.

        `observe` walks `seed, seed + 1, ...`, so this is where it stopped. It is a property of
        the observation because the observation is what knows the convention -- version_5 kept a
        table of next seeds beside its ledger, which is the same fact stored twice and able to
        disagree with itself once a run is interrupted.
        """
        return self.seed + self.pairs

    def __repr__(self) -> str:
        return (f'<{self.first} {self.score:.4f} +/- {self.error:.4f} against {self.second}, '
                f'{self.decisive:,}/{self.pairs:,} decisive at {self.board}>')


def _arm(dealing, waiting, size: Size, seed: int, board) -> object:
    """
    One game of a pair: `dealing` deals, and each chair is seeded by where it is sitting.

    The seeds are a function of the pair and the chair alone, so the other arm -- which seats the
    same two bots the other way round -- hands each chair the identical stream.
    """
    dealing.reseed(seed * STREAM)
    waiting.reseed(seed * STREAM + 1)
    return driver.play_game(dealing, waiting, size, seed=seed, board=board)


def play_pair(first, second, size: Size, seed: int, board=None) -> tuple:
    """
    One pair: two games on one deck, with the deal swapped and nothing else.

    Returns the two records, because the score is a **reading** of them rather than something
    computed alongside -- `share_of` is that reading, and a caller wanting to review what happened
    has the games rather than a number somebody already decided.
    """
    return (_arm(first, second, size, seed, board),
            _arm(second, first, size, seed, board))


def share_of(games) -> float:
    """The first bot's share of a pair, in `{0.0, 0.5, 1.0}`. It dealt the first game only."""
    forward, back = games
    return ((1.0 if forward.winner is Player.FIRST else 0.0)
            + (1.0 if back.winner is Player.SECOND else 0.0)) / 2.0


def observe(first, second, size: Size, pairs: int, seed: int = 0, board=None,
            report=None) -> Observation:
    """
    `pairs` pairs of one matchup, which is the single observation a rating is fitted from.

    A bot is anything answering §4.6's protocol with a `name`: it is reseeded per arm rather than
    rebuilt, because a head is minutes to solve and what is wanted is a replayable pair and not a
    fresh object. Seeds run `seed, seed + 1, ...`, so two observations with different `seed` share
    no deck and one observation is reproducible from its own fields.

    The records are dropped. A review wants one game and not ten thousand, and `play_pair` is
    where a caller goes for it.
    """
    got = []
    for at in range(pairs):
        got.append(share_of(play_pair(first, second, size, seed + at, board)))
        if report is not None and (at + 1) % max(1, pairs // 10) == 0:
            report(at + 1, pairs, float(np.mean(got)))
    return Observation(first.name, second.name, tuple(board) if board else driver.nil(size),
                       tuple(got), seed)


def seated(hero, base, size: Size, pairs: int, seed: int = 0, board=None,
           report=None) -> tuple:
    """
    `(pone, dealer)`: what `hero` takes over `base` **from each seat separately**, at one board.

    **A pair cannot split its score by seat on its own**, because both arms change who sits where
    at once. So each deck is played a third time with `base` in both chairs, and that game is
    the counterfactual for both arms: the chairs are seeded by where they sit, so the arm where
    `hero` deals differs from it in the dealer's policy alone, and the arm where it waits in the
    pone's alone. A seat's reading is the hero's win in its arm less `base`'s win from that chair
    in the shared game -- `-1`, `0` or `+1` a deck -- carried as `0.5 + diff / 2`, so each is an
    ordinary `Observation` in `{0, 0.5, 1}`: its `score` is that seat's score over a half and its
    `error` is from its own spread (§4.3r).

    **Against the board's own asymmetry, and not against 0.5 of the games.** The dealer wins
    most near-target boards whoever deals, so a seat's raw win rate says how the board leans and
    not what the model gained; differencing against `base` in the same chair on the same deck is
    what removes it.

    `base` is two instances of one rung, because one object reseeded for both chairs would hand
    the second chair's stream to the first. The pair's own score is `pone + dealer - 0.5`, so
    nothing a pair measured is lost by reading it this way.
    """
    mine, theirs = base
    if mine is theirs:
        raise ValueError('the counterfactual game needs two instances of the base rung: one '
                         'object in both chairs is reseeded twice and plays one chair\'s stream')
    pone, dealer = [], []
    for at in range(pairs):
        deck = seed + at
        dealing = _arm(hero, mine, size, deck, board).winner is Player.FIRST
        waiting = _arm(mine, hero, size, deck, board).winner is Player.SECOND
        alone = _arm(mine, theirs, size, deck, board).winner is Player.FIRST
        dealer.append(0.5 + (int(dealing) - int(alone)) / 2)
        pone.append(0.5 + (int(waiting) - int(not alone)) / 2)
        if report is not None and (at + 1) % max(1, pairs // 10) == 0:
            report(at + 1, pairs, float(np.mean(pone)), float(np.mean(dealer)))
    board = tuple(board) if board else driver.nil(size)
    return tuple(Observation(f'{hero.name}@{chair}', mine.name, board, tuple(got), seed)
                 for chair, got in (('pone', pone), ('dealer', dealer)))


def _packed(observations) -> dict:
    """
    A run of observations as arrays, with the ragged part carried as offsets.

    Matchups differ in how many pairs they played, so the per-pair scores are one flat array plus
    the boundaries into it -- `model/solver.py` packs its spreads the same way, and a ragged list
    of arrays is the thing `np.savez` cannot store without pickling.
    """
    scores = [one.scores for one in observations]
    return {
        'first': np.array([one.first for one in observations] or [], dtype='<U64'),
        'second': np.array([one.second for one in observations] or [], dtype='<U64'),
        'board': np.array([one.board for one in observations], dtype=np.int64).reshape(-1, 2),
        'seed': np.array([one.seed for one in observations], dtype=np.int64),
        'at': np.cumsum([0] + [len(one) for one in scores]).astype(np.int64),
        'scores': np.array([one for run in scores for one in run], dtype=np.float64),
    }


def save(observations, path, size: Size):
    """
    Write a run of observations, keyed to the game they were taken at.

    **The key is the `Size` because that is what cannot be seen in the numbers.** A score of 0.62
    looks the same whatever deck produced it, so observations from two games would pool into one
    rating table without anything reading wrong -- which is the failure a filename cannot prevent
    and a digest can. The write is atomic, so a killed run leaves the old file or the new one.
    """
    return artifact.save(path, _packed(tuple(observations)), generator=_GENERATOR,
                         keyed_to=artifact.digest_of(size),
                         provides=('first', 'second', 'board', 'seed', 'at', 'scores'))


def load(path, size: Size = None) -> tuple:
    """
    Read a run back. **Pass the `size` whenever the result is going into a fit.**

    Omitting it loads whatever is there, which is what an inspector wants; passing it is what
    makes a ledger from another game refuse to be pooled with this one. The generator carries
    `PACKING`, so a file written to an older shape is refused by the same check.

    Merging two runs is `load(a) + load(b)`. An observation is immutable and names both of its
    rungs, so there is nothing for a merge to reconcile.
    """
    got = artifact.load(path, generator=_GENERATOR,
                        keyed_to=None if size is None else artifact.digest_of(size),
                        requires=('first', 'second', 'board', 'seed', 'at', 'scores'))
    at, scores = got.arrays['at'], got.arrays['scores']
    return tuple(
        Observation(str(got.arrays['first'][i]), str(got.arrays['second'][i]),
                    tuple(int(one) for one in got.arrays['board'][i]),
                    tuple(float(one) for one in scores[at[i]:at[i + 1]]),
                    int(got.arrays['seed'][i]))
        for i in range(len(got.arrays['first'])))

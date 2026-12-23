"""
Self-play Monte Carlo for the pegging phase (DESIGN.md §6.4, §9.2, §10.1).

**Every-visit Monte Carlo over §9.1's information sets.** Play a hand; credit every decision in it
with the point differential from that decision to the end of the hand, from the acting seat's own
view. The policy is a softmax over the resulting action values, which is the same update stage 1
uses (§6.3) so both stages anneal the same way.

**Deals come from the discard solver, not from a deck.** §10.1's middle distribution: the hands a
pegging model must be good at are the hands players actually keep, and stage 1 is what says which
those are. Sampling uniformly from `C(52,4)` would spend most of its budget on holdings no policy
would ever keep. Both seats draw from `keep_dist`, and a draw is rejected unless the eight cards
could coexist in one deck.

**This is knowingly not an equilibrium solver.** In an imperfect-information game, self-play Monte
Carlo converges to a fixed point that need not be an equilibrium and can cycle — §2.4 records v3's
regret-matching experiments beating it substantially on the opening, and §5.7 keeps that machinery
in scope. The update rule is therefore kept small and separable, so a different one can replace it
without touching the kernel.

**What the table cannot fix.** §2.3's 44% coverage miss is a property of the key and the sampling
scheme, not of what each slot holds — training longer does not reach a key the sampler never
generates. That is §9.2's argument for function approximation, and it is why this module reports
its load factor and its unvisited-key rate rather than only its throughput.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from version_4.src.discard.nodes import CHOOSE_SIX, deal_to_node, nodes
from version_4.src.jit.dealing import draw_throw, shuffle, take
from version_4.src.discard.solve import DiscardSolver
from version_4.src.pegging import kernel
from version_4.src.pegging.key import HELD, SLOT
from version_4.src.rules.cards import DEALT, DECK, RANKS, SUITS
from version_4.src.rules.limits import all_keeps
from version_4.src.rules.seats import Seat

#: slots in the table. v3 visited 5.76M keys at 2^30 episodes, so this keeps the load factor near a
#: third — high enough not to waste memory, low enough that linear probing stays short.
CAPACITY = 1 << 24

#: load factor past which the table is too full to trust; probing degrades and, at the limit,
#: `kernel.probe` starts refusing inserts
MAX_LOAD = 0.7

#: v3's training temperature, in the standard convention (§11.1). v3 wrote it as sharpness τ = 1.
TRAIN_TEMPERATURE = 1.0

#: copies of a rank in a deck — the constraint that makes two keeps compatible
COPIES = len(SUITS)

#: cards in a deck, as a plain int so the compiled paths can close over it
DECK_SIZE = len(DECK)


def keep_table() -> np.ndarray:
    """`(1820, 4)` of rank orders — the keeps stage 2 is keyed by (§7.1.1)."""
    return np.array([list(keep) for keep in all_keeps()], dtype=np.int64)


@njit(cache=True)
def _compatible(first, second, counts):
    """Whether two four-card keeps could be dealt from one deck."""
    for rank in range(counts.shape[0]):
        counts[rank] = 0
    for index in range(HELD):
        counts[first[index]] += 1
        counts[second[index]] += 1
    for rank in range(counts.shape[0]):
        if counts[rank] > COPIES:
            return False
    return True


@njit(cache=True)
def _draw(cdf):
    """Inverse-CDF draw, clamped — one searchsorted beats a choice over 1,820 outcomes."""
    index = np.searchsorted(cdf, np.random.random())
    return index if index < len(cdf) else len(cdf) - 1


@njit(cache=True)
def _deal_one(deck, six, deal_index, throw_cdf, keep_index, keep_flush_flag, choose, keeps):
    """
    One deal: twelve cards off one deck, each six-card hand thrown by stage 1.

    Seeds nothing — the caller owns the stream, so a deal inside a training loop continues that
    loop's sequence instead of restarting it.
    """
    shuffle(deck, 2 * DEALT)
    for seat in range(2):
        take(deck, seat * DEALT, six, DEALT)
        node, throw = draw_throw(six, DEALT, deal_index, throw_cdf, choose, seat)
        # the keep's class and flush live in node coordinates, so no rotation is needed here
        keeps[seat, 0] = keep_index[node, throw]
        keeps[seat, 1] = keep_flush_flag[node, throw]


@njit(cache=True)
def sample_deals(count, deal_index, throw_cdf, keep_index, keep_flush_flag, choose,
                 out_pone, out_dealer, out_flush, seed):
    """
    Deal twelve cards from one deck and let stage 1 throw — the deal, not the keeps.

    **This replaces drawing each seat's keep independently, which was biased.** The earlier
    sampler drew from the two keep marginals and rejected pairs that could not coexist, giving

        P(a, b) ∝ pone[a] · dealer[b] · 1[a and b fit in one deck]

    That enforces *feasibility* but not the right *conditional*. Cards are dealt from one deck, so
    the two holdings are negatively dependent in a graded way: measured on real deals, a pone
    holding no kings sits opposite a dealer averaging 0.52 kings, and a pone holding two or more
    sits opposite 0.26 — half as many. Rejection reproduced almost none of that, because the
    impossible cases it removes are rare while the depletion it ignores is everywhere.

    Dealing properly is exact by construction and needs no correction at all. It also makes the
    flush bit exact — read off the cards actually held, rather than sampled from a per-keep rate.
    """
    np.random.seed(seed)
    deck = np.arange(DECK_SIZE).astype(np.int64)
    six = np.empty(DEALT, np.int64)
    keeps = np.empty((2, 2), np.int64)

    for row in range(count):
        _deal_one(deck, six, deal_index, throw_cdf, keep_index, keep_flush_flag, choose, keeps)
        out_pone[row] = keeps[0, 0]
        out_dealer[row] = keeps[1, 0]
        out_flush[row, 0] = keeps[0, 1]
        out_flush[row, 1] = keeps[1, 1]
    return count


@njit(cache=True)
def run_episodes(episodes, keep_ranks, deal_index, throw_weights, keep_index, keep_flush_flag,
                 choose, keys, values, counts, temperature, seed):
    """
    Play `episodes` hands and fold every decision back into the table.

    The whole loop is compiled: returning to Python once per episode would cost more than the
    episode. Returns totals the caller turns into `TrainingStats`.
    """
    np.random.seed(seed)

    hands = np.empty((2, HELD), np.int64)
    left = np.empty(2, np.int64)
    flush = np.empty(2, np.int64)
    deck = np.arange(DECK_SIZE).astype(np.int64)
    six = np.empty(DEALT, np.int64)
    keeps = np.empty((2, 2), np.int64)

    slots = np.empty(kernel.MAX_DECISIONS, np.int64)
    actions = np.empty(kernel.MAX_DECISIONS, np.int64)
    seats = np.empty(kernel.MAX_DECISIONS, np.int64)
    running = np.empty(kernel.MAX_DECISIONS, np.int64)
    ranks = np.empty(kernel.MAX_DECISIONS, np.int64)

    points = np.zeros(2, np.int64)
    decisions = 0
    missed = 0

    for _ in range(episodes):
        # --- the deal (§10.1): twelve cards off one deck, stage 1 throws ------------------
        _deal_one(deck, six, deal_index, throw_weights, keep_index, keep_flush_flag,
                  choose, keeps)
        pone = keeps[0, 0]
        dealer = keeps[1, 0]

        for index in range(HELD):
            hands[kernel.PONE, index] = keep_ranks[pone, index]
            hands[kernel.DEALER, index] = keep_ranks[dealer, index]
        left[kernel.PONE] = HELD
        left[kernel.DEALER] = HELD
        flush[kernel.PONE] = keeps[0, 1]
        flush[kernel.DEALER] = keeps[1, 1]

        # --- the hand -------------------------------------------------------------------
        pone_points, dealer_points, made = kernel.play_hand(
            hands, left, flush, keys, values, counts, temperature, True,
            slots, actions, seats, running, ranks)

        points[kernel.PONE] += pone_points
        points[kernel.DEALER] += dealer_points
        decisions += made

        # --- the credit (every-visit Monte Carlo) ---------------------------------------
        final = np.empty(2, np.int64)
        final[kernel.PONE] = pone_points - dealer_points
        final[kernel.DEALER] = dealer_points - pone_points

        for step in range(made):
            slot = slots[step]
            if slot < 0:
                missed += 1
                continue
            action = actions[step]
            values[slot, action] += final[seats[step]] - running[step]
            counts[slot, action] += 1

    return points[kernel.PONE], points[kernel.DEALER], decisions, missed


@dataclass
class Table:
    """The learned pegging table, and the arrays the kernel works on directly."""

    keys: np.ndarray
    values: np.ndarray
    counts: np.ndarray

    @classmethod
    def empty(cls, capacity: int = CAPACITY) -> 'Table':
        if capacity & (capacity - 1):
            raise ValueError('capacity must be a power of two; the probe masks rather than mods')
        return cls(np.full(capacity, -1, np.int64),
                   np.zeros((capacity, HELD), np.float32),
                   np.zeros((capacity, HELD), np.int32))

    @property
    def occupied(self) -> int:
        return int((self.keys != -1).sum())

    @property
    def load(self) -> float:
        return self.occupied / len(self.keys)

    @property
    def nbytes(self) -> int:
        return self.keys.nbytes + self.values.nbytes + self.counts.nbytes

    def action_values(self, slot: int) -> np.ndarray:
        """Mean return per action, with unvisited actions at zero (§9.2's coverage problem)."""
        seen = self.counts[slot]
        return np.where(seen > 0, self.values[slot] / np.maximum(seen, 1), 0.0)


@dataclass
class TrainingStats:
    """Enough to answer whether the numbers are plausible before `δ_peg` is measured."""

    episodes: int = 0
    seconds: float = 0.0
    points: np.ndarray = field(default_factory=lambda: np.zeros(2))
    #: cards laid — always eight per hand
    plays: int = 0
    #: plays that reached no table row: a forced play, or a table too full to insert
    missed: int = 0
    keys: int = 0
    load: float = 0.0

    @property
    def decisions(self) -> int:
        """
        Plays that were actually keyed.

        Distinct from `plays`, and v3 counted the two separately for the same reason: a play with
        one legal card is not a decision, teaches nothing, and is deliberately not stored (§9.1).
        Conflating them overstates coverage by the share of the hand that is forced.
        """
        return self.plays - self.missed

    @property
    def per_second(self) -> float:
        return self.episodes / self.seconds if self.seconds else 0.0

    @property
    def mean_points(self) -> np.ndarray:
        """
        Pegging points per hand, per seat.

        A plausibility check rather than a target: v3 records no per-seat pegging mean to compare
        against, so what is asserted is the sign — the dealer pegs more than the pone, because the
        pone leads and the dealer takes most gos and last cards.
        """
        return self.points / max(self.episodes, 1)

    @property
    def differential(self) -> float:
        """The dealer's pegging edge, which is positive in real cribbage."""
        return float(self.mean_points[SLOT[Seat.DEALER]] - self.mean_points[SLOT[Seat.PONE]])

    def __str__(self) -> str:
        pone, dealer = self.mean_points
        return (f'{self.episodes:,} episodes in {self.seconds:.0f}s '
                f'({self.per_second:,.0f}/s); pone {pone:.3f} dealer {dealer:.3f} '
                f'(diff {self.differential:+.3f}); {self.keys:,} keys, load {self.load:.2f}')


def train(episodes: int, table: Table = None, temperature: float = TRAIN_TEMPERATURE,
          seed: int = 0, throw_weights: np.ndarray = None,
          chunk: int = 1 << 24, verbose: bool = True) -> tuple[Table, TrainingStats]:
    """
    Train for `episodes` self-play hands.

    Args:
        throw_weights: `(2, 962988, 15)` — stage 1's discard policy (§6.3), solved on demand if
            absent. Deals are dealt from a deck and *thrown* by this policy, rather than drawn from
            the keep marginals: the two seats' holdings are negatively dependent and drawing them
            independently loses that (see `sample_deals`).
        chunk: episodes per compiled call. Only affects how often progress is reported and the
            load factor is checked.
    """
    if throw_weights is None:
        throw_weights = DiscardSolver().solve(verbose=False).weights

    table = Table.empty() if table is None else table
    ranks = keep_table()
    node_table = nodes()
    deal_index = deal_to_node()
    # float32 cumulative, and the node columns left at their stored widths. The sampler reads
    # these at random across a million nodes, so the bytes per access are the whole cost: as
    # float64 with int64 columns this working set was 460 MB and every draw missed cache.
    weights = np.ascontiguousarray(np.cumsum(throw_weights, axis=2), dtype=np.float32)
    keep_index = np.ascontiguousarray(node_table.keep_index, dtype=np.int16)
    keep_flags = np.ascontiguousarray(node_table.keep_flush, dtype=np.int8)
    choose = np.ascontiguousarray(CHOOSE_SIX)

    stats = TrainingStats()
    started = time.perf_counter()
    done = 0
    while done < episodes:
        batch = min(chunk, episodes - done)
        pone, dealer, plays, missed = run_episodes(
            batch, ranks, deal_index, weights, keep_index, keep_flags, choose,
            table.keys, table.values, table.counts, temperature, seed + done)

        stats.episodes += batch
        stats.points += np.array([pone, dealer], dtype=float)
        stats.plays += plays
        stats.missed += missed
        done += batch

        stats.load = table.load
        if stats.load > MAX_LOAD:
            raise RuntimeError(
                f'table {stats.load:.0%} full after {done:,} episodes; probing degrades and '
                f'inserts start being refused. Raise CAPACITY rather than training on.')
        if verbose:
            stats.seconds = time.perf_counter() - started
            stats.keys = table.occupied
            print(f'  {done:,}/{episodes:,}  {stats.per_second:,.0f}/s  '
                  f'{stats.keys:,} keys  load {stats.load:.3f}', flush=True)

    stats.seconds = time.perf_counter() - started
    stats.keys = table.occupied
    return table, stats


if __name__ == '__main__':
    count = int(float(sys.argv[1])) if len(sys.argv) > 1 else 1 << 22
    _, summary = train(count)
    print(summary)

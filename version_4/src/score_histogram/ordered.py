"""
Who reaches their target first, when a hand would carry both players past it (DESIGN.md §8.1.1).

`K` is a histogram over hand *totals*, and §7.1.2 names the one thing totals cannot express: near
121 the hand stops the instant someone crosses (§3.4), so a successor where both players end past
the target is not an outcome at all — one of them crossed first and the rest was never awarded.
§8.1 assumes that mass away. Measured against §8.5's oracle, that assumption costs an RMSE of
**0.106 inside `rem <= 21` and a worst case of 0.47**, and sweeping the two extremes brackets the
root at 0.437 to 0.681. It is the largest error left in the solver, and it is not a tuning problem.

This is the fix, and it is the *smallest* thing that fixes it. The naive reading is that the kernel
must become a distribution over ordered award sequences — far larger than `K` and far slower to
estimate. It does not. The sweep never needs the sequence; it needs one number per state:

    win_now[seat, a_h, a_v]  =  P(the hero, on `seat`, takes `a_h` points
                                 before the villain takes `a_v`)

where `a = 121 - score` is what each player still needs. That is a `(2, 122, 122)` table, and it
collapses the whole ordering question into a lookup the sweep already has the indices for.

**Granularity, and why lumping a show is safe.** The stream is heels, the play card by card, the
pone's show, the dealer's show, the crib (§3.4). Awards within *one* seat's show can be lumped:
nothing from the other seat interleaves them, so their internal order cannot change who crosses
first. The play cannot be lumped — the seats alternate there, and that is precisely where a pone
pegs out ahead of a dealer holding twenty-four.

**Nothing here re-describes the rules.** The stream comes from `rules/hand.award_stream`, the same
generator that defines the award order, driven by decisions replayed from §7.1.3's compiled deal
(§7.3.4). The cost is one Python expansion per hand, which is why this is a few million hands and
not a hundred million — and it does not need a hundred million, because the thresholds the sweep
actually reads are small ones that nearly every hand resolves.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from version_4.src.lattice.empirical import rebuild
from version_4.src.pegging import kernel
from version_4.src.rules.build import rules_build
from version_4.src.rules.cards import DEALT
from version_4.src.rules.hand import TARGET, award_stream
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram.generate import (DECK_SIZE, KEPT, PARTS_SIZE,
                                                    RECORD_SIZE, play_one)
from version_4.src.jit.dealing import seed as seed_compiled

#: thresholds run 1..121 — a player needs at least one point and at most the whole board
MAX_NEEDED = TARGET

#: room for `a = 0` (already won, never queried) and one past the end, so the two-pointer scan
#: never has to special-case the boundary
SPAN = MAX_NEEDED + 2

CHUNK = 100_000

ARTIFACT = 'ordered_race'


@dataclass(frozen=True, slots=True)
class Ordered:
    """
    How often each seat won the race to its own threshold, over hands played from level scores.

    Counts rather than rates, for §4.6's reason: a threshold pair met by every hand and one met by
    four must not look alike.
    """

    pone_first: np.ndarray
    dealer_first: np.ndarray
    neither: np.ndarray
    hands: int
    policy: str
    seed: int
    seconds: float
    build: str = field(default_factory=rules_build)

    @property
    def resolved(self) -> np.ndarray:
        """Hands in which somebody reached their threshold — the complement of `neither`."""
        return self.pone_first + self.dealer_first

    def rates(self) -> tuple[np.ndarray, np.ndarray]:
        """`(pone first, dealer first)` as probabilities over all hands."""
        return self.pone_first / self.hands, self.dealer_first / self.hands

    def share(self, fallback: float = 0.5) -> np.ndarray:
        """
        `share[slot, a_hero, a_villain]` — P(the hero wins the hand **given** somebody does.

        A conditional, not a probability of winning: the sweep takes the *mass* from `K`, which is
        measured on twenty times as many hands, and asks this table only the question `K` cannot
        answer. That split keeps the two measurements from having to agree about anything except
        the thing each is good at, and it makes the sweep's total mass exactly one by construction.

        `fallback` covers threshold pairs no hand in the run ever resolved. They carry essentially
        no mass in `K` either, so the value barely matters — but leaving it as a named parameter
        makes it possible to check that, rather than assume it.
        """
        pone = self.pone_first.astype(np.float64)
        dealer = self.dealer_first.astype(np.float64)

        def ratio(mine, theirs):
            total = mine + theirs
            return np.where(total > 0, mine / np.maximum(total, 1.0), fallback)

        # hero as pone reads the table as built; hero as dealer reads it with the thresholds
        # swapped, which is the same identity that keeps §4.4 true of the sweep
        return np.stack([ratio(pone, dealer), ratio(dealer.T, pone.T)])

    @property
    def unresolved(self) -> int:
        """Queried threshold pairs no hand ever resolved — where `share` is a guess."""
        inner = np.s_[1:MAX_NEEDED + 1, 1:MAX_NEEDED + 1]
        return int((self.resolved[inner] == 0).sum())

    def closes(self) -> float:
        """
        Largest failure of `pone_first + dealer_first + neither == hands`.

        Every hand falls in exactly one of the three, so this is zero or the scan below is wrong —
        the cheapest possible check on it, and it caught a real inversion in `neither`.

        Checked over queried thresholds only. A threshold of zero means "already won" and one past
        the board is unreachable; both margins are left unfilled deliberately rather than given
        meanings nothing asks for.
        """
        inner = np.s_[1:MAX_NEEDED + 1, 1:MAX_NEEDED + 1]
        return float(np.abs((self.resolved + self.neither)[inner] - self.hands).max())

    def __repr__(self) -> str:
        pone, dealer = self.rates()
        return (f'<ordered race: {self.hands:,} hands; both need 1 -> pone first '
                f'{pone[1, 1]:.4f} / dealer first {dealer[1, 1]:.4f}; '
                f'closes {self.closes():g}; {self.seconds:.0f}s>')


def hitting(stream, seat: Seat) -> np.ndarray:
    """
    `t[a]` — the index of the award at which `seat` first holds `a` points, or a large sentinel.

    Non-decreasing in `a` by construction, which is what lets the caller sweep both seats with two
    pointers instead of comparing every pair of thresholds.
    """
    times = np.full(SPAN, len(stream) + 1, dtype=np.int64)
    times[0] = -1
    running = 0
    for index, (owner, points) in enumerate(stream):
        if owner is not seat or points == 0:
            continue
        for step in range(running + 1, min(running + points, MAX_NEEDED) + 1):
            times[step] = index
        running += points
    return times


def tally(stream, marks_pone, marks_dealer, corner) -> None:
    """
    Fold one hand's award stream into the three counts, in time linear in what it scored.

    Nothing here writes a rectangle or a row. For a fixed hand both hitting-time curves are
    non-decreasing, so for each threshold the other seat's crossing point moves one way only: the
    thresholds a seat wins form a **suffix**, and marking where that suffix starts is enough. The
    same trick handles `neither`, which is a rectangle with one corner. Two cumulative sums at the
    end of the run turn every mark into a count — paid once instead of once per hand, which is the
    difference between this finishing and not.
    """
    pone = hitting(stream, Seat.PONE)
    dealer = hitting(stream, Seat.DEALER)
    made_pone = min(int(sum(pts for owner, pts in stream if owner is Seat.PONE)), MAX_NEEDED)
    made_dealer = min(int(sum(pts for owner, pts in stream if owner is Seat.DEALER)), MAX_NEEDED)

    # the pone takes `a_p` before the dealer takes `a_d` exactly when its hitting time is smaller
    if made_pone:
        start = np.searchsorted(dealer[1:MAX_NEEDED + 1], pone[1:made_pone + 1], side='right') + 1
        np.add.at(marks_pone, (np.arange(1, made_pone + 1), start), 1)
    if made_dealer:
        start = np.searchsorted(pone[1:MAX_NEEDED + 1], dealer[1:made_dealer + 1], side='right') + 1
        np.add.at(marks_dealer, (np.arange(1, made_dealer + 1), start), 1)

    # neither reaches: every threshold pair above what each actually made
    corner[made_pone + 1, made_dealer + 1] += 1


def measure(parts: dict, hands: int, policy: str = 'solved+pegging@greedy', seed: int = 0,
            temperature: float = 1e-9, verbose: bool = True) -> Ordered:
    """
    Play `hands` from level scores and record who won each race.

    Level scores, because the table is a property of a *hand* and not of a position: the sweep
    supplies the thresholds. Nothing here may stop early — `award_stream` is consumed to the end,
    which is exactly what `play_hand` refuses to do and why this does not use it.
    """
    deck = np.arange(DECK_SIZE).astype(np.int64)
    six = np.empty(DEALT, np.int64)
    keep = np.empty((2, KEPT), np.int64)
    crib = np.empty(KEPT, np.int64)
    ranks = np.empty((2, KEPT), np.int64)
    left = np.empty(2, np.int64)
    flush = np.empty(2, np.int64)
    thrown = np.empty((2, 2), np.int64)
    record = np.empty(RECORD_SIZE, np.int64)
    hand_parts = np.empty(PARTS_SIZE, np.int64)
    buffers = [np.empty(kernel.MAX_DECISIONS, np.int64) for _ in range(5)]

    marks_pone = np.zeros((SPAN, SPAN), dtype=np.int64)
    marks_dealer = np.zeros((SPAN, SPAN), dtype=np.int64)
    corner = np.zeros((SPAN, SPAN), dtype=np.int64)

    seed_compiled(seed)
    started = time.perf_counter()
    for done in range(hands):
        _, _, laid = play_one(
            deck, parts['node_of'], parts['rotation_of'], parts['rotations'],
            parts['throw_cdf'], parts['throws'], parts['choose_six'], parts['choose_four'],
            parts['show_hand'], parts['show_crib'], parts['jack_low'],
            parts['keep_index'], parts['throw_class'],
            parts['table'].keys, parts['table'].values, parts['table'].counts,
            temperature, six, keep, ranks, crib, left, flush, thrown, *buffers, record, hand_parts)
        deal, discard, choose = rebuild(record, laid)
        stream = [(award.seat, award.points) for award in award_stream(deal, discard, choose)]
        tally(stream, marks_pone, marks_dealer, corner)

        if verbose and (done + 1) % CHUNK == 0:
            rate = (done + 1) / (time.perf_counter() - started)
            print(f'  {done + 1:,}/{hands:,}  {rate:,.0f} hands/s', flush=True)

    # each mark opened a suffix of thresholds; the running sums close them
    pone_first = np.cumsum(marks_pone, axis=1)
    dealer_first = np.cumsum(marks_dealer, axis=1).T
    # a hand that made 10 leaves nobody short until the threshold exceeds 10, so the corner
    # opens *upward* — a prefix sum, not a suffix one
    neither = corner.cumsum(0).cumsum(1)
    return Ordered(pone_first=pone_first, dealer_first=dealer_first, neither=neither,
                   hands=hands, policy=policy, seed=seed,
                   seconds=time.perf_counter() - started)


def save(table: Ordered, path) -> None:
    np.savez_compressed(path, pone_first=table.pone_first, dealer_first=table.dealer_first,
                        neither=table.neither, hands=table.hands, policy=table.policy,
                        seed=table.seed, seconds=table.seconds, build=table.build)


def load(path) -> Ordered:
    with np.load(path, allow_pickle=False) as data:
        return Ordered(pone_first=data['pone_first'], dealer_first=data['dealer_first'],
                       neither=data['neither'], hands=int(data['hands']),
                       policy=str(data['policy']), seed=int(data['seed']),
                       seconds=float(data['seconds']), build=str(data['build']))

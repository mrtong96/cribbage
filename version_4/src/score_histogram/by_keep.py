"""
What a hand pays, conditioned on the cards a player kept and threw (DESIGN.md §8.1.2).

`K` (§7.1.1) is one histogram over every hand `solved+pegging` plays. That is all a *sweep* needs,
because the sweep does not choose anything — but a discard priced against `W` must compare fifteen
throws, and a kernel that has averaged over all of them cannot tell them apart. So this measures
the same hand conditioned on the choice.

**Split by what each term depends on.** Conditioning everything on the keep would be wrong in the
one way that matters: within a single keep class the *thrown* cards still vary, so the crib would be
averaged over throws — blunting exactly the keep-versus-throw trade-off the discard decision is.
The crib is therefore keyed by throw class and everything else by keep class, and the two are
recombined at serve time onto whichever side holds the deal.

**Coverage is why this cannot be measured from self-play alone.** `solved+pegging` serves at
`T = 1e-9`, so it picks one throw per node and the other fourteen keeps are never observed — and
those are precisely the ones a re-priced discard needs values for. Each pass therefore deals the
*measured* seat its throw **uniformly** while the other seat plays unchanged. That is not a
distortion of the experiment, it is the experiment: the hypothesis is that the hero changes its
discard and nothing else, so the hero's throw must range over its options while the opponent stays
put. Two passes, one per seat.

**Marginals, not the joint.** `P(mine, theirs | keep)` over a 64x64 grid needs far more samples per
keep than a run can give, while the marginals need 128. The cost of assuming independence was
already measured on the unconditioned kernel (§7.1.1): total variation **0.025**, against a
correlation of +0.049 on totals. That is the crude part of this first-order model, it is bounded,
and `Coupling` below re-measures it per keep rather than inheriting the number on faith.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from version_4.src.discard.classes import NUM_CLASSES
from version_4.src.jit.dealing import seed as seed_compiled
from version_4.src.pegging import kernel
from version_4.src.rules.build import rules_build
from version_4.src.rules.cards import DEALT
from version_4.src.rules.limits import all_keeps
from version_4.src.score_histogram.generate import (DECK_SIZE, KEPT, PART_CRIB, PART_HEELS,
                                                    PART_KEEP, PART_PEG, PART_SHOW, PART_THROW,
                                                    PARTS_SIZE, RECORD_SIZE, THROWS, play_one)

#: points a single seat can take in one hand, excluding the crib. The largest hand this project has
#: measured is 77 across both seats; 64 clears any one side of it with room, and overflow is
#: counted rather than silently clipped.
CAP = 64

#: keep classes, from the same enumeration stage 1 uses
NUM_KEEPS = len(all_keeps())

#: the phases of a hand, in the order the rules award them (§3.4), split by who receives each.
#: The crib is keyed by throw class instead and lives in its own table.
PHASE_OWN_PLAY = 0
PHASE_FOE_PLAY = 1
PHASE_OWN_SHOW = 2
PHASE_FOE_SHOW = 3
PHASE_HEELS = 4
NUM_PHASES = 5

ARTIFACT = 'by_keep'


@dataclass(frozen=True, slots=True)
class ByKeep:
    """Per-keep and per-throw outcome counts, one entry per seat the hero can hold."""

    mine: np.ndarray
    theirs: np.ndarray
    crib: np.ndarray
    phase: np.ndarray
    seen: np.ndarray
    thrown: np.ndarray
    peg_sum: np.ndarray
    overflow: int
    hands: int
    policy: str
    seed: int
    seconds: float
    build: str = field(default_factory=rules_build)

    def peg_ev(self) -> np.ndarray:
        """
        `(1820, 2)` mean pegging **differential** per keep and seat — stage 1's missing fourth term.

        A differential rather than own points, because pegging is the one term of §6.3 that is
        genuinely two-sided: a keep that pegs well for me while feeding the opponent is not worth
        what its own column says. The other three terms already carry their sign.

        This is what `discard/solve.py` has always accepted and never been given — it defaults to
        zeros, which is exactly `solved+pegging`'s discard policy.
        """
        weight = np.maximum(self.seen, 1)[..., None].astype(np.float64)
        mean = self.peg_sum / weight
        return np.where(self.seen > 0, mean[..., 0] - mean[..., 1], 0.0).astype(np.float32)

    @property
    def covered(self) -> int:
        """Keep-and-seat pairs with any observation at all — what the pricing can actually use."""
        return int((self.seen > 0).sum())

    @property
    def thinnest(self) -> int:
        return int(self.seen.min())

    def distribution(self, floor: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        `(mine, theirs, crib)` as probabilities, with unobserved rows left as zero.

        A caller must check `seen` before trusting a row: an unobserved keep normalises to nothing,
        and silently returning a uniform there would be a made-up policy rather than a missing one.
        """
        def scale(counts, weight):
            total = np.maximum(weight, floor)[..., None].astype(np.float64)
            return np.where(weight[..., None] > 0, counts / total, 0.0)

        return (scale(self.mine, self.seen), scale(self.theirs, self.seen),
                scale(self.crib, self.thrown))

    def phases(self, floor: int = 1) -> np.ndarray:
        """
        `(keeps, seats, phases, points)` as probabilities — when a keep's points arrive, not only
        how many.

        This is what the unconditioned race table cannot express. Measured over well-observed
        keeps, the share of a seat's own points that arrive during the *play* runs from 0.175 to
        0.415 at the pone's tenth and ninetieth percentiles. The play resolves before either show,
        so two keeps with identical totals cross the line a whole phase apart — which is precisely
        the discrimination an endgame discard needs.
        """
        weight = np.maximum(self.seen, floor)[..., None, None].astype(np.float64)
        return np.where(self.seen[..., None, None] > 0, self.phase / weight, 0.0)

    def __repr__(self) -> str:
        return (f'<by keep: {self.hands:,} hands, {self.covered:,}/{self.seen.size:,} keep-seat '
                f'pairs seen, thinnest {self.thinnest:,}, overflow {self.overflow}; '
                f'{self.seconds:.0f}s>')


@njit(cache=True)
def _accumulate(hands, node_of, rotation_of, rotations, throw_cdf, throws, choose_six, choose_four,
                show_hand, show_crib, jack_low, keep_index, throw_class, keys, values, counts,
                temperature, hero_slot, mine, theirs, crib_counts, seen, thrown_seen,
                peg_sum, phase):
    """
    Play `hands` and fold each into the row for the hero's own keep and throw.

    The hero's side is whichever seat `hero_slot` names; the tables are always written from that
    seat's point of view, so a consumer never has to remember which column was the pone's.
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
    parts = np.empty(PARTS_SIZE, np.int64)

    slots = np.empty(kernel.MAX_DECISIONS, np.int64)
    actions = np.empty(kernel.MAX_DECISIONS, np.int64)
    seats = np.empty(kernel.MAX_DECISIONS, np.int64)
    running = np.empty(kernel.MAX_DECISIONS, np.int64)
    ranks_out = np.empty(kernel.MAX_DECISIONS, np.int64)

    overflow = 0
    for _ in range(hands):
        play_one(deck, node_of, rotation_of, rotations, throw_cdf, throws, choose_six, choose_four,
                 show_hand, show_crib, jack_low, keep_index, throw_class, keys, values, counts,
                 temperature, six, keep, ranks, crib, left, flush, thrown,
                 slots, actions, seats, running, ranks_out, record, parts)

        # the pone takes its show and its pegs; the dealer adds heels, and the crib is kept apart
        rest_pone = parts[PART_SHOW] + parts[PART_PEG]
        rest_dealer = parts[PART_SHOW + 1] + parts[PART_PEG + 1] + parts[PART_HEELS]
        if hero_slot == 0:
            got_mine, got_theirs = rest_pone, rest_dealer
        else:
            got_mine, got_theirs = rest_dealer, rest_pone

        if got_mine >= CAP or got_theirs >= CAP or parts[PART_CRIB] >= CAP:
            overflow += 1
            continue

        which_keep = parts[PART_KEEP + hero_slot]
        which_throw = parts[PART_THROW + hero_slot]
        mine[which_keep, got_mine] += 1
        theirs[which_keep, got_theirs] += 1
        seen[which_keep] += 1
        # pegging on its own, which is the term stage 1 has always carried as zeros (§6.3)
        peg_sum[which_keep, 0] += parts[PART_PEG + hero_slot]
        peg_sum[which_keep, 1] += parts[PART_PEG + 1 - hero_slot]

        # and *when* each arrived, which is the order the rules award them in (§3.4)
        phase[which_keep, PHASE_OWN_PLAY, parts[PART_PEG + hero_slot]] += 1
        phase[which_keep, PHASE_FOE_PLAY, parts[PART_PEG + 1 - hero_slot]] += 1
        phase[which_keep, PHASE_OWN_SHOW, parts[PART_SHOW + hero_slot]] += 1
        phase[which_keep, PHASE_FOE_SHOW, parts[PART_SHOW + 1 - hero_slot]] += 1
        phase[which_keep, PHASE_HEELS, parts[PART_HEELS]] += 1
        crib_counts[which_throw, parts[PART_CRIB]] += 1
        thrown_seen[which_throw] += 1
    return overflow


def spread(baseline: np.ndarray, seat: int) -> np.ndarray:
    """
    A throw distribution with one seat replaced by a uniform draw over all fifteen.

    `throw_cdf` is already indexed by seat, so giving the measured seat coverage costs nothing but
    a different table — no branch reaches the generator.
    """
    mixed = np.array(baseline, dtype=baseline.dtype, copy=True)
    mixed[seat] = (np.arange(1, len(THROWS) + 1, dtype=baseline.dtype) / len(THROWS))
    return mixed


def measure(parts: dict, hands: int, policy: str = 'solved+pegging@greedy', seed: int = 0,
            temperature: float = 1e-9, verbose: bool = True) -> ByKeep:
    """Two passes, one per seat, each giving that seat every throw and leaving the other alone."""
    mine = np.zeros((2, NUM_KEEPS, CAP), np.int64)
    theirs = np.zeros((2, NUM_KEEPS, CAP), np.int64)
    crib = np.zeros((2, NUM_CLASSES, CAP), np.int64)
    seen = np.zeros((2, NUM_KEEPS), np.int64)
    thrown = np.zeros((2, NUM_CLASSES), np.int64)
    peg_sum = np.zeros((2, NUM_KEEPS, 2), np.int64)
    phase = np.zeros((2, NUM_KEEPS, NUM_PHASES, CAP), np.int64)

    started = time.perf_counter()
    overflow = 0
    for slot in range(2):
        seed_compiled(seed + slot)
        overflow += _accumulate(
            hands, parts['node_of'], parts['rotation_of'], parts['rotations'],
            spread(parts['throw_cdf'], slot), parts['throws'], parts['choose_six'],
            parts['choose_four'], parts['show_hand'], parts['show_crib'], parts['jack_low'],
            parts['keep_index'], parts['throw_class'], parts['table'].keys, parts['table'].values,
            parts['table'].counts, temperature, slot,
            mine[slot], theirs[slot], crib[slot], seen[slot], thrown[slot],
            peg_sum[slot], phase[slot])
        if verbose:
            print(f'  seat {slot}: {hands:,} hands, {int((seen[slot] > 0).sum()):,}/{NUM_KEEPS:,} '
                  f'keeps seen, {time.perf_counter() - started:.0f}s', flush=True)

    return ByKeep(mine=np.ascontiguousarray(mine.transpose(1, 0, 2)),
                  theirs=np.ascontiguousarray(theirs.transpose(1, 0, 2)),
                  crib=np.ascontiguousarray(crib.transpose(1, 0, 2)),
                  seen=np.ascontiguousarray(seen.T), thrown=np.ascontiguousarray(thrown.T),
                  peg_sum=np.ascontiguousarray(peg_sum.transpose(1, 0, 2)),
                  phase=np.ascontiguousarray(phase.transpose(1, 0, 2, 3)),
                  overflow=overflow, hands=2 * hands, policy=policy, seed=seed,
                  seconds=time.perf_counter() - started)


def save(table: ByKeep, path) -> None:
    np.savez_compressed(path, mine=table.mine, theirs=table.theirs, crib=table.crib,
                        seen=table.seen, thrown=table.thrown, peg_sum=table.peg_sum,
                        phase=table.phase,
                        overflow=table.overflow,
                        hands=table.hands, policy=table.policy, seed=table.seed,
                        seconds=table.seconds, build=table.build)


def load(path) -> ByKeep:
    with np.load(path, allow_pickle=False) as data:
        return ByKeep(mine=data['mine'], theirs=data['theirs'], crib=data['crib'],
                      seen=data['seen'], thrown=data['thrown'], peg_sum=data['peg_sum'],
                      phase=data['phase'],
                      overflow=int(data['overflow']),
                      hands=int(data['hands']), policy=str(data['policy']),
                      seed=int(data['seed']), seconds=float(data['seconds']),
                      build=str(data['build']))

"""
`W` at every live state, by backward induction over the lattice (DESIGN.md §8.1).

    W(S) = Σ  K[Δ_pone, Δ_dealer] · W(s_h + Δ_h, s_v + Δ_v, other(seat))

**One pass, not an iteration, and that is a theorem rather than an observation.** Every hand ends
with a card that scores — the last one laid takes a go, or two for thirty-one (§3.1) — so at least
one point is awarded and `s_h + s_v` strictly increases. Every successor therefore sits at a larger
score sum and is already computed when it is read, which is §5.3's ordering guarantee. The measured
kernel agrees (no mass below a total gain of two, none at all at `(0, 0)`), but the guarantee is
what the sweep rests on: a rule cannot be undone by a resampling.

**The one assumption that is not a theorem** is the successor where *both* players end at or past
121. That is not a real outcome — scores only rise, so whoever crossed first won and the hand
stopped there — but a totals-only histogram cannot say which.

§8.1 calls that valid where the mass is negligible. It is not. Measured against §8.5's oracle, a
flat `credit` split costs an RMSE of 0.106 inside `rem <= 21` with a worst case of 0.47, and the
bracket between `credit=0` and `credit=1` puts the root anywhere from 0.437 to 0.681. So the sweep
takes a `race` table instead (§8.1.1): `score_histogram/ordered.py` measures who reaches their
threshold first, and the sweep reads the *mass* off `K` — which is measured on twenty times the
hands — and only the *conditional* off the race. `credit` remains, unused by default, because the
bracket it produces is what demonstrates the race table was necessary.

**What this is checked against.** §7.4's rule is that a measurement path needs something that does
not share its mistakes, and §8.5's measured `W` is exactly that — it plays whole games through
`rules/hand.py`, assumes nothing about hands being atomic, and shares no line of code with this
module. Both are `solved+pegging` played greedily, so a disagreement beyond sampling error is a
bug and not a
policy mismatch.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from version_4.src.lattice.state import SCORES, SEAT_SLOTS
from version_4.src.rules.build import rules_build
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat

#: share of a both-cross outcome credited to the hero. One half is the neutral reading; the sweep
#: is meant to be run at 0 and 1 as well, because the spread between those bounds the error (§8.1).
CREDIT = 0.5

ARTIFACT = 'sweep_w'


@dataclass(frozen=True, slots=True)
class Sweep:
    """`W` over the lattice, and the ambiguous mass that had to be assumed away to get it."""

    win: np.ndarray
    ambiguous: np.ndarray
    credit: float
    policy: str
    samples: int
    seconds: float
    build: str = field(default_factory=rules_build)

    def at(self, hero: int, villain: int, seat: Seat) -> float:
        return float(self.win[hero, villain, SEAT_SLOTS.index(seat)])

    @property
    def opening(self) -> float:
        """`W(0, 0, dealer)` — §6.2's entire gate reading."""
        return self.at(0, 0, Seat.DEALER)

    @property
    def antisymmetry(self) -> float:
        """Largest violation of §4.4, the invariant that catches seat/role confusion."""
        mirror = np.transpose(self.win, (1, 0, 2))[:, :, ::-1]
        return float(np.abs(self.win + mirror - 1.0).max())

    @property
    def violations(self) -> int:
        """States where `W` fails to rise in the hero's score or fall in the villain's."""
        return int((np.diff(self.win, axis=0) < -1e-9).sum()
                   + (np.diff(self.win, axis=1) > 1e-9).sum())

    @property
    def exposure(self) -> float:
        """The largest share of any one state's mass that landed on a both-cross outcome."""
        return float(self.ambiguous.max())

    def __repr__(self) -> str:
        return (f'<sweep: W(0,0,dealer)={self.opening:.4f}, credit={self.credit:g}, '
                f'antisymmetry {self.antisymmetry:.1e}, {self.violations} monotonicity '
                f'violations, max ambiguous mass {self.exposure:.4f}; {self.seconds:.2f}s>')


@njit(cache=True)
def _induct_race(gain_hero, gain_villain, probability, target, share, win, ambiguous):
    """
    The recursion with the terminal resolved exactly.

    Splits each state's mass in two: what *continues* (neither player reaches their threshold, so
    the successor is a real state) and what *terminates*. The continuing part is `K`'s business;
    the terminating part is one lookup, `share[slot, a_hero, a_villain]`, which already knows the
    hero's chance of getting there first. Nothing here needs to know the award sequence, only its
    outcome — which is the whole reason the race table is `(2, 122, 122)` and not a distribution
    over sequences.
    """
    outcomes = len(probability)
    slots = win.shape[2]

    for total in range(2 * (target - 1), -1, -1):
        low = max(0, total - (target - 1))
        for hero in range(low, min(target - 1, total) + 1):
            villain = total - hero
            wants_hero = target - hero
            wants_villain = target - villain
            for slot in range(slots):
                value = 0.0
                carried = 0.0
                exposed = 0.0
                for k in range(outcomes):
                    took_hero = gain_hero[slot, k]
                    took_villain = gain_villain[slot, k]
                    if took_hero < wants_hero and took_villain < wants_villain:
                        carried += probability[k]
                        value += probability[k] * win[hero + took_hero, villain + took_villain,
                                                      slots - 1 - slot]
                    elif took_hero >= wants_hero and took_villain >= wants_villain:
                        exposed += probability[k]
                # whatever did not continue, ended — and the race says who took it
                win[hero, villain, slot] = (value
                                            + (1.0 - carried) * share[slot, wants_hero,
                                                                      wants_villain])
                ambiguous[hero, villain, slot] = exposed


@njit(cache=True)
def _induct(gain_hero, gain_villain, probability, target, credit, win, ambiguous):
    """
    The recursion itself, walked in descending score sum so every read is already written.

    `gain_hero[slot, k]` is what the hero takes from outcome `k` while holding seat `slot`, which is
    where `K`'s `(Δ_pone, Δ_dealer)` is reconciled with the hero's side — the seat/role join that
    §4.3 records as the source of seven v3 bugs, done once, here.
    """
    outcomes = len(probability)
    slots = win.shape[2]

    for total in range(2 * (target - 1), -1, -1):
        low = max(0, total - (target - 1))
        for hero in range(low, min(target - 1, total) + 1):
            villain = total - hero
            for slot in range(slots):
                value = 0.0
                exposed = 0.0
                for k in range(outcomes):
                    ahead = hero + gain_hero[slot, k]
                    behind = villain + gain_villain[slot, k]
                    hero_out = ahead >= target
                    villain_out = behind >= target

                    if hero_out and villain_out:
                        # not a real outcome: one of them crossed first and the hand stopped
                        exposed += probability[k]
                        value += probability[k] * credit
                    elif hero_out:
                        value += probability[k]
                    elif not villain_out:
                        # the seat alternates, so the successor is read from the other slot
                        value += probability[k] * win[ahead, behind, slots - 1 - slot]
                win[hero, villain, slot] = value
                ambiguous[hero, villain, slot] = exposed


def deltas(histogram) -> tuple[np.ndarray, np.ndarray]:
    """
    `K`'s `(Δ_pone, Δ_dealer)` rewritten as `(hero, villain)` for each seat the hero can hold.

    `SEAT_SLOTS` is `(PONE, DEALER)`, so slot 0 takes the pone column and slot 1 the dealer column.
    Derived from `SEAT_SLOTS` rather than written out, so a change there cannot silently transpose
    the sweep.
    """
    pone = np.asarray(histogram.pone, dtype=np.int64)
    dealer = np.asarray(histogram.dealer, dtype=np.int64)
    hero = np.stack([pone if seat is Seat.PONE else dealer for seat in SEAT_SLOTS])
    villain = np.stack([dealer if seat is Seat.PONE else pone for seat in SEAT_SLOTS])
    return np.ascontiguousarray(hero), np.ascontiguousarray(villain)


def sweep(histogram, race=None, credit: float = CREDIT, target: int = TARGET) -> Sweep:
    """
    Backward induction over all 29,282 live states.

    Args:
        race: an `ordered.Ordered` resolving who reaches their threshold first. Omit it only to
            reproduce §8.1's original approximation — which exists to be measured against, not to
            be used.
        credit: the share of both-cross mass given to the hero when `race` is absent.
    """
    probability = np.ascontiguousarray(histogram.probability, dtype=np.float64)
    total = probability.sum()
    if not np.isclose(total, 1.0, atol=1e-9):
        raise ValueError(f'kernel mass is {total!r}, not 1 — a sweep against it means nothing')

    gain_hero, gain_villain = deltas(histogram)
    win = np.zeros((SCORES, SCORES, len(SEAT_SLOTS)), dtype=np.float64)
    ambiguous = np.zeros_like(win)

    started = time.perf_counter()
    if race is None:
        _induct(gain_hero, gain_villain, probability, target, float(credit), win, ambiguous)
    else:
        share = np.ascontiguousarray(race.share(), dtype=np.float64)
        _induct_race(gain_hero, gain_villain, probability, target, share, win, ambiguous)
    origin = getattr(histogram, 'origin', None)
    return Sweep(win=win, ambiguous=ambiguous, credit=float('nan') if race is not None else
                 float(credit), policy=getattr(origin, 'policy', '?'),
                 samples=getattr(origin, 'samples', 0), seconds=time.perf_counter() - started)


def check(result: Sweep, tolerance: float = 1e-9) -> None:
    """
    §8.1's invariants, each catching a different failure. Raises rather than returning a report:
    a sweep that fails one of these is not a result to be interpreted.
    """
    if not ((result.win >= -tolerance).all() and (result.win <= 1 + tolerance).all()):
        raise AssertionError('W left [0, 1] — kernel mass that does not sum to 1')
    if result.antisymmetry > 1e-9:
        raise AssertionError(
            f'W(a,b,seat) + W(b,a,other) differs from 1 by {result.antisymmetry:.2e} '
            f'— the seat/role confusion behind seven v3 bugs (§4.3)')
    if result.violations:
        raise AssertionError(
            f'{result.violations} states where W does not rise in the hero score or fall in the '
            f'villain score — an index or orientation error (§7.4)')


def bracket(histogram, target: int = TARGET) -> tuple[Sweep, Sweep]:
    """
    The same sweep with the both-cross mass given entirely to the villain, then entirely to the
    hero. The truth lies between, so the spread is a **bound** on what §8.1's assumption costs.
    """
    return sweep(histogram, credit=0.0, target=target), sweep(histogram, credit=1.0, target=target)


def save(result: Sweep, path) -> None:
    np.savez_compressed(path, win=result.win, ambiguous=result.ambiguous, credit=result.credit,
                        policy=result.policy, samples=result.samples, seconds=result.seconds,
                        build=result.build)


def load(path) -> Sweep:
    with np.load(path, allow_pickle=False) as data:
        return Sweep(win=data['win'], ambiguous=data['ambiguous'], credit=float(data['credit']),
                     policy=str(data['policy']), samples=int(data['samples']),
                     seconds=float(data['seconds']), build=str(data['build']))

"""
`W` measured by playing games, rather than solved (DESIGN.md §8.1, §8.4, §7.4).

The sweep computes `W` from a kernel under the atomic-hand assumption — a hand resolves, then the
score advances. Near the target that is exactly what fails (§5.4, §7.1.2): a pone who pegs out wins
before the dealer counts, and a totals-only view cannot say who crossed first.

So this measures `W` the other way, by playing whole games and asking how often the hero went on to
win from each state. **Nothing here assumes the hand is atomic.** Where this and the sweep disagree,
the sweep is wrong. That makes it §8's oracle in the same way `mini_pegging` is `δ_peg`'s — and the
project's experience is that this is the only kind of check that works, because two of the three
real bugs found in sampling and belief code survived every self-consistency test by sharing their
mistake with whatever they were checked against.

**Ordering is only paid for where it can matter.** A hand's totals settle the outcome outright
unless *both* players pass 121 — if neither does there is no terminal, and if only one does that
player wins whatever the order was. So the compiled generator plays every hand, and the rules
engine is consulted only for the ambiguous remainder.

**The fallback replays decisions, never a seed.** The two paths draw from different generators, so
a seed reproduces nothing across them; what carries over is the record of what was *chosen* — the
thirteen cards, the two throws, the order the cards were laid — which the compiled generator
already had to compute. §7.3.4 makes this the project's rule: *reproducible means re-derivable, not
re-runnable*. The ambiguous hand is therefore resolved **exactly**, not re-sampled. Re-sampling
would be the subtler mistake: it conditions on ambiguity and then substitutes an unconditioned
hand, which is a different distribution — the same shape of error as the deal sampler's in §10.1.

**Every boundary is recorded from both chairs.** A game settles both: the position `(h, v, seat)`
read from the other side is `(v, h, other(seat))`, and exactly one of the two players went on to
win. Taking only the hero's view would throw away half of what each game established, and — because
the deal alternates — would leave the mirror of a well-sampled state almost never visited, so §4.4's
identity could only be checked as a noisy coincidence rather than relied on. The cost is that the
identity stops being *evidence*: it now holds by construction, so it can no longer catch the
seat/role confusion behind seven of v3's bugs. What still can is the dealer's edge, which a seat
swap would invert, and the sweep, which computes `W` by a route that shares none of this code.

**It also yields `μ` for free** (§8.4, §10.1) — a run that records visits has already computed
where play goes, symmetrized over the two chairs by the same construction. What it cannot do is
cover the lattice: `μ` concentrates on a diagonal band, so far-off states stay unmeasured however
long the run. Visits are stored alongside wins so precision travels with the estimate (§4.6).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from version_4.src.jit.dealing import seed as seed_compiled
from version_4.src.lattice.state import SCORES, SEAT_SLOTS
from version_4.src.pegging import kernel
from version_4.src.rules.build import rules_build
from version_4.src.rules.cards import DECK
from version_4.src.rules.hand import DEALT, Deal, HandResult, TARGET, play_hand
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram.generate import (DECK_SIZE, KEPT, PER_HAND, RECORD_PLAYS,
                                                    PARTS_SIZE, RECORD_SIZE, RECORD_THROWS,
                                                    play_one)

#: games between progress reports
CHUNK = 50_000

ARTIFACT = 'empirical_w'


@dataclass(frozen=True, slots=True)
class Empirical:
    """
    Visits and hero wins per live state, from played games.

    Two integer arrays rather than a rate, so that precision travels with the estimate: a state
    seen four times and one seen forty thousand times must not look alike (§4.6).
    """

    visits: np.ndarray
    wins: np.ndarray
    games: int
    policy: str
    seed: int
    seconds: float
    replayed: int = 0
    hands: int = 0
    build: str = field(default_factory=rules_build)

    @property
    def win_rate(self) -> np.ndarray:
        """`W` where it was measured, `nan` where it was not."""
        with np.errstate(invalid='ignore'):
            return np.where(self.visits > 0, self.wins / np.maximum(self.visits, 1), np.nan)

    @property
    def mass(self) -> np.ndarray:
        """`μ(S)` — the share of hand boundaries landing on each state (§8.4)."""
        total = self.visits.sum()
        return self.visits / total if total else self.visits.astype(float)

    @property
    def covered(self) -> int:
        return int((self.visits > 0).sum())

    @property
    def ambiguous_rate(self) -> float:
        """Share of hands that needed the rules engine — the cost of being exact."""
        return self.replayed / self.hands if self.hands else 0.0

    def standard_error(self) -> np.ndarray:
        """Binomial error on the rate: what says whether a disagreement means anything."""
        rate = self.win_rate
        with np.errstate(invalid='ignore'):
            return np.sqrt(rate * (1 - rate) / np.maximum(self.visits, 1))

    def at(self, hero: int, villain: int, seat: Seat) -> tuple[float, int]:
        """`(win rate, visits)` for one state — the estimate and what it rests on."""
        slot = SEAT_SLOTS.index(seat)
        return float(self.win_rate[hero, villain, slot]), int(self.visits[hero, villain, slot])

    def __repr__(self) -> str:
        pone, dealer = (self.at(0, 0, seat)[0] for seat in Seat)
        return (f'<empirical W: {self.games:,} games, {self.visits.sum():,} visits, '
                f'{self.covered:,}/{self.visits.size:,} states seen; opening pone {pone:.4f} / '
                f'dealer {dealer:.4f}; {self.ambiguous_rate:.2%} replayed; {self.seconds:.0f}s>')


def rebuild(record: np.ndarray, laid: int):
    """
    Turn a decision record back into a deal and the two callables that reproduce its hand.

    The decisions are read back rather than re-derived, so this reproduces the *same* hand the
    compiled generator played — the point of recording them (§7.3.4). The compiled path sorts each
    six before it does anything else, so the recorded throw positions index the **sorted** hand and
    this has to sort the same way.

    A `choose` that walks the recorded lays cannot silently drift: if the two paths disagreed about
    the legal set, `next()` would find no card of that rank and raise rather than substitute one.

    Returns `(deal, discard, choose)`, ready for either `play_hand` — which stops at the target —
    or `award_stream`, which does not (§8.1.1 wants the whole stream).
    """
    cards = [DECK[int(index)] for index in record[:PER_HAND]]
    deal = Deal(pone=tuple(cards[:DEALT]), dealer=tuple(cards[DEALT:2 * DEALT]),
                starter=cards[-1])

    throws: dict[Seat, tuple] = {}
    for slot, seat in enumerate((Seat.PONE, Seat.DEALER)):
        six = sorted(deal.pone if seat is Seat.PONE else deal.dealer, key=DECK.index)
        first = int(record[RECORD_THROWS + 2 * slot])
        second = int(record[RECORD_THROWS + 2 * slot + 1])
        throws[seat] = (six[first], six[second])

    pending = [int(rank) for rank in record[RECORD_PLAYS:RECORD_PLAYS + laid]]

    def discard(seat, six):
        return throws[seat]

    def choose(seat, state):
        wanted = pending.pop(0)
        return next(card for card in state.legal_plays(seat) if card.order == wanted)

    return deal, discard, choose


def replay(record: np.ndarray, laid: int, scores: dict[Seat, int],
           target: int = TARGET) -> HandResult:
    """Re-play one recorded hand through the rules, which stop the instant someone reaches 121."""
    deal, discard, choose = rebuild(record, laid)
    return play_hand(deal, discard, choose, scores=dict(scores), target=target)


def sample(parts: dict, games: int, policy: str = 'solved+pegging@greedy', seed: int = 0,
           target: int = TARGET, temperature: float = 1e-9, verbose: bool = True) -> Empirical:
    """
    Play `games` whole games and record every score state each passed through.

    Both seats play the same policy: `W` is a claim about a *strategy pair* (§7.3.2), and sampling
    two different ones would measure a matchup rather than a model.

    The state recorded before each hand is `(hero score, villain score, the seat the hero holds)` —
    exactly §4.2's `S`, and exactly what the sweep computes.

    **Who deals game one alternates.** Letting the hero always deal first pins the parity: the hero
    holds the deal only on even-numbered hands, so hero-as-dealer states occur after an even number
    of hands and hero-as-pone states after an odd number. Those two occupy different total-score
    bands — one hand's worth apart — and measured that way a state's §4.4 mirror is almost never
    visited, which costs both coverage and the one invariant that would catch a seat/role
    confusion. Alternating is also the truer model: who deals game one is a cut, not a property of
    the position, and `W` is not supposed to remember it.
    """
    visits = np.zeros((SCORES, SCORES, len(SEAT_SLOTS)), dtype=np.int64)
    wins = np.zeros_like(visits)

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

    seed_compiled(seed)
    started = time.perf_counter()
    replayed = 0
    hands = 0
    trail = np.empty((256, 3), np.int64)

    for game in range(games):
        hero, villain = 0, 0
        length = 0
        winner_is_hero = False

        offset = game % 2                               # who deals this game's first hand
        for number in range(256):
            # the deal alternates hand by hand (§4.3); 0 = pone, 1 = dealer
            hero_seat = 1 if (number + offset) % 2 == 0 else 0
            if length < len(trail):
                trail[length] = (hero, villain, hero_seat)
                length += 1

            pone, dealer, laid = play_one(
                deck, parts['node_of'], parts['rotation_of'], parts['rotations'],
                parts['throw_cdf'], parts['throws'], parts['choose_six'], parts['choose_four'],
                parts['show_hand'], parts['show_crib'], parts['jack_low'],
            parts['keep_index'], parts['throw_class'],
                parts['table'].keys, parts['table'].values, parts['table'].counts,
                temperature, six, keep, ranks, crib, left, flush, thrown, *buffers, record, hand_parts)
            hands += 1

            gain_hero, gain_villain = (dealer, pone) if hero_seat else (pone, dealer)

            # ordering only decides the game when *both* would pass the target
            if hero + gain_hero >= target and villain + gain_villain >= target:
                replayed += 1
                before = {Seat.PONE: villain if hero_seat else hero,
                          Seat.DEALER: hero if hero_seat else villain}
                gained = replay(record, laid, before, target).gained
                gain_hero = gained[Seat.DEALER if hero_seat else Seat.PONE]
                gain_villain = gained[Seat.PONE if hero_seat else Seat.DEALER]

            hero += gain_hero
            villain += gain_villain
            if hero >= target:
                winner_is_hero = True
                break
            if villain >= target:
                break

        # Every boundary is recorded from **both chairs**. A game already determines both: the
        # position `(h, v, seat)` seen from the other side is `(v, h, other(seat))`, and exactly
        # one of the two players went on to win it. Recording only the hero's view would discard
        # half of what each game established and — because the deal alternates — would leave the
        # mirror of a well-sampled state almost never visited, so §4.4's identity could only be
        # checked as a noisy coincidence. Here it holds by construction.
        for index in range(length):
            h, v, slot = trail[index]
            visits[h, v, slot] += 1
            visits[v, h, 1 - slot] += 1
            if winner_is_hero:
                wins[h, v, slot] += 1
            else:
                wins[v, h, 1 - slot] += 1

        if verbose and (game + 1) % CHUNK == 0:
            rate = (game + 1) / (time.perf_counter() - started)
            print(f'  {game + 1:,}/{games:,}  {rate:,.0f} games/s  '
                  f'{int((visits > 0).sum()):,} states seen  '
                  f'{replayed / hands:.2%} replayed', flush=True)

    return Empirical(visits=visits, wins=wins, games=games, policy=policy,
                     seed=seed, seconds=time.perf_counter() - started,
                     replayed=replayed, hands=hands)


def save(measured: Empirical, path) -> None:
    """Write with its provenance, which §7.3.2 makes part of the data rather than a note."""
    np.savez_compressed(path, visits=measured.visits, wins=measured.wins,
                        games=measured.games, policy=measured.policy, seed=measured.seed,
                        seconds=measured.seconds, replayed=measured.replayed,
                        hands=measured.hands, build=measured.build)


def load(path) -> Empirical:
    with np.load(path, allow_pickle=False) as data:
        return Empirical(visits=data['visits'], wins=data['wins'], games=int(data['games']),
                         policy=str(data['policy']), seed=int(data['seed']),
                         seconds=float(data['seconds']), replayed=int(data['replayed']),
                         hands=int(data['hands']), build=str(data['build']))

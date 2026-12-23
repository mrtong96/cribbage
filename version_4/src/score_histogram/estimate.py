"""
Estimating `K` (DESIGN.md §7.1.3, §7.3.2).

Assembles the pieces: `discard/serving.throw_distribution` says what stage 1 throws, the trained
table says how the play goes, and `generate` runs both at half a million hands a second. What comes
back is a `ScoreHistogram` carrying its own `Origin`, because §7.3.2 makes a kernel without its
generating policy indistinguishable from a stale one.

**Hands are sampled from level scores and never truncated.** §3.4 stops a hand the instant a player
reaches 121, but the largest hand this project has measured is 77 points (§8.2.1), so from 0-0
nothing can terminate early. What comes out is the **unconditioned** kernel — a whole hand played
to its end — which is exactly what §8's sweep wants outside the histogram boundary and exactly what
fails inside it (§7.1.2).

**The policy is a distribution over throws.** Greedy is its cold end, and a mixed discard needs no
change here (§2.4, §5.7).
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

from version_4.src.discard.nodes import (CHOOSE_SIX, ROTATION_TABLE, deal_to_node,
                                         deal_to_rotation, nodes)
from version_4.src.discard.serving import throw_distribution
from version_4.src.pegging.serving import load
from version_4.src.pegging.train import Table
from version_4.src.rules.cards import RANKS, Rank
from version_4.src.rules.showtable import CHOOSE_FOUR, tables
from version_4.src.score_histogram.generate import THROWS, generate
from version_4.src.score_histogram.histogram import Origin, ScoreHistogram, from_counts

#: hands per compiled call; only affects how often progress is reported
CHUNK = 5_000_000

#: serving temperature for the play. Zero is greedy, which §9.3.1 measured as the cold end of an
#: indistinguishable cluster and therefore how the trained table is served.
PLAY_TEMPERATURE = 1e-9


@dataclass(frozen=True, slots=True)
class Coverage:
    """
    How far into the tail a run reached.

    Reported because §7.1.3's whole difficulty is that the tail converges last while mattering
    most, so a run that says only how many hands it played has not said the useful thing.
    """

    samples: int
    support: int
    singletons: int
    rarest: float
    seconds: float

    @property
    def per_second(self) -> float:
        return self.samples / self.seconds if self.seconds else 0.0

    def __str__(self) -> str:
        return (f'{self.samples:,} hands in {self.seconds:.0f}s ({self.per_second:,.0f}/s); '
                f'{self.support} outcomes, {self.singletons} seen once, '
                f'rarest {self.rarest:.2e}')


def machinery(table: Table = None, discard_temperature: float = 0.0):
    """Everything `generate` needs, loaded once. The tables are large; the caller should reuse."""
    show_hand, show_crib = tables()
    table_of_nodes = nodes()
    return dict(
        node_of=deal_to_node(),
        rotation_of=deal_to_rotation(),
        rotations=ROTATION_TABLE.astype(np.int64),
        throw_cdf=throw_distribution(discard_temperature),
        throws=THROWS,
        choose_six=CHOOSE_SIX,
        choose_four=CHOOSE_FOUR,
        show_hand=show_hand,
        show_crib=show_crib,
        jack_low=Rank.JACK.order,
        keep_index=table_of_nodes.keep_index,
        throw_class=table_of_nodes.throw_class,
        table=table if table is not None else load(
            'version_4/resources/models/peg_table.npz'),
    )


def estimate(samples: int, policy: str = 'solved+pegging@greedy', seed: int = 0,
             parts: dict = None, temperature: float = PLAY_TEMPERATURE,
             verbose: bool = True) -> tuple[ScoreHistogram, Coverage]:
    """Play `samples` hands and tally `(Δ_pone, Δ_dealer)`."""
    parts = machinery() if parts is None else parts
    counts: Counter = Counter()
    started = time.perf_counter()
    done = 0

    while done < samples:
        batch = min(CHUNK, samples - done)
        pone = np.empty(batch, np.int64)
        dealer = np.empty(batch, np.int64)
        generate(batch, parts['node_of'], parts['rotation_of'], parts['rotations'],
                 parts['throw_cdf'], parts['throws'], parts['choose_six'], parts['choose_four'],
                 parts['show_hand'], parts['show_crib'], parts['jack_low'],
                 parts['table'].keys, parts['table'].values, parts['table'].counts,
                 temperature, pone, dealer, seed + done)
        counts.update(zip(pone.tolist(), dealer.tolist()))
        done += batch
        if verbose:
            rate = done / (time.perf_counter() - started)
            print(f'  {done:,}/{samples:,}  {rate:,.0f}/s  {len(counts)} outcomes', flush=True)

    seconds = time.perf_counter() - started
    histogram = from_counts(counts, Origin(policy, samples, seed))
    coverage = Coverage(samples, len(counts),
                        sum(1 for count in counts.values() if count == 1),
                        min(counts.values()) / samples, seconds)
    return histogram, coverage


def stability(samples: int, seeds=(0, 1), **kwargs) -> float:
    """
    Total variation between two independently seeded estimates of the same `K`.

    §7.1.3's sampling error, measured rather than asserted — and the quantity §4.6 says propagates
    into `W` amplified by the number of hands between `S` and the terminal. Two runs disagreeing
    here bound how much of any downstream difference can be real.
    """
    parts = kwargs.pop('parts', None) or machinery()
    first, _ = estimate(samples, seed=seeds[0], parts=parts, verbose=False, **kwargs)
    second, _ = estimate(samples, seed=seeds[1], parts=parts, verbose=False, **kwargs)
    cells = set(zip(first.pone.tolist(), first.dealer.tolist()))
    cells |= set(zip(second.pone.tolist(), second.dealer.tolist()))
    return 0.5 * sum(abs(first.probability_of(*cell) - second.probability_of(*cell))
                     for cell in cells)

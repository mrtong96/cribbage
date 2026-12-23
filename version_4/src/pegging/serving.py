"""
Playing the trained pegging table at a real table (DESIGN.md §9.1, §11.1).

The trainer and the bot must key on **exactly** the same abstraction, or the bot plays from one
information set while the table was learned on another — and nothing errors. §9.1 makes `key.py`
the sole owner of the layout for that reason, and everything here goes through it.

Two details are easy to get wrong and both are silent:

* **the flush bit is fixed at the discard.** It says whether the four cards *kept* were one suit,
  which is a fact about the keep, not about whatever is left mid-play. Recomputing it from the
  remaining cards would agree on the first lay and drift after — a subset of a mixed keep can be
  single-suited. The bot therefore remembers its own keep (§7.2's `Memory`);
* **the action axis is the distinct ranks of the holding, ascending.** The kernel serves an index
  into that list, so a serving path that indexed by card position instead would read a value that
  belongs to a different card.

**Temperature is the whole point of this module.** v3 found the serving temperature to be the
binding abstraction rather than the data: retuning that one scalar moved `δ_peg` from 0.648 to
0.252, more than a billion extra episodes bought. So a trained table is not a policy until a
temperature is chosen, and the choice is measured rather than assumed (§11.1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from version_4.src.pegging import kernel
from version_4.src.pegging.key import flush_bucket, pack_from_state
from version_4.src.pegging.train import Table
from version_4.src.rules.cards import Card
from version_4.src.rules.pegging import PlayState
from version_4.src.rules.seats import Seat


@dataclass(slots=True)
class TrainedPegging:
    """A trained table plus the temperature it is served at."""

    table: Table
    temperature: float

    def values(self, seat: Seat, state: PlayState, legal, memory) -> np.ndarray:
        """
        What the table says each legal card is worth here.

        A key the trainer never visited returns zeros — flat, so the serving rule spreads evenly.
        §2.3 measured that at 44% of real decisions for v3's table, which is why this is a
        deliberate fallback rather than an oversight.
        """
        keep = memory.get('keep') if memory else None
        flush = flush_bucket(keep) if keep else 0

        packed = pack_from_state(state, seat, flush)
        slot = int(kernel.probe(self.table.keys, np.int64(packed), False))
        if slot < 0:
            return np.zeros(len(legal))

        learned = self.table.action_values(slot)
        # the kernel's action index is the position among the *distinct* ranks held, ascending
        held = sorted({card.rank.order for card in state.hands[seat]})
        return np.array([learned[held.index(card.rank.order)]
                         if card.rank.order in held else 0.0 for card in legal])

    def coverage(self, seat: Seat, state: PlayState, memory) -> bool:
        """Whether this information set is in the table at all — §2.3's diagnostic."""
        keep = memory.get('keep') if memory else None
        packed = pack_from_state(state, seat, flush_bucket(keep) if keep else 0)
        return int(kernel.probe(self.table.keys, np.int64(packed), False)) >= 0


def save(table: Table, path) -> None:
    """
    Write a table in **serving** form: occupied rows only, and mean action values.

    A trainer's table is mostly holes — the 2^30 run filled 28% of its capacity, so three quarters
    of 671 MB was empty slots. And `counts` exist to *form* the mean, not to use it; serving never
    reads them. Dropping both takes the artifact to 113 MB with nothing a bot needs left out.
    """
    live = table.keys != -1
    means = np.where(table.counts[live] > 0,
                     table.values[live] / np.maximum(table.counts[live], 1), 0.0)
    np.savez_compressed(path, keys=table.keys[live], means=means.astype(np.float32))


def load(path) -> Table:
    """
    A table written by `save`, or the raw one the trainer produced.

    A served table is rebuilt at its own capacity rather than the trainer's, so slots differ — that
    is harmless, because nothing outside this module holds a slot across a save. Counts come back
    as ones so `action_values` returns the stored mean unchanged.
    """
    with np.load(path) as data:
        if 'means' in data:
            keys, means = data['keys'], data['means']
            capacity = 1 << max(int(np.ceil(np.log2(max(len(keys), 1) * 3))), 4)
            rebuilt = Table.empty(capacity)
            for key, row in zip(keys, means):
                slot = int(kernel.probe(rebuilt.keys, np.int64(key), True))
                rebuilt.values[slot] = row
                rebuilt.counts[slot] = 1
            return rebuilt
        return Table(data['keys'], data['values'], data['counts'])

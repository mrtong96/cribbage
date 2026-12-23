"""
The pegging information set (DESIGN.md §9.1).

**The key is the model.** v3 measured the same search over the same game as a 35,490-node problem
or a 7.4M-node problem depending only on what the key kept, which is why §9.1 insists the key is
chosen before the learner and why every size estimate in §9.2 is quoted against a named key.

This is v3's key, deliberately unchanged:

    (seat, count, own ranks, pile tail, opponent cards left, opponent said go, flush bucket)

M5's acceptance is *reproducing* v3's `δ_peg`, and a number reproduced under a different
abstraction would not be a reproduction. Widening the key is real work with a real payoff — §9.1
names the opponent's shown ranks as the obvious first try — but it belongs to iteration milestone
I2, where a candidate is measured against this incumbent rather than substituted for it.

**What it drops is the play history**, which v3 named the largest remaining approximation in its
whole design: a policy keyed this way cannot infer what the opponent holds from what they have
already played. The tension §9.1 records is that this key is *simultaneously too fine for the data
and too coarse for the strategy* — v3 never saturated it at any affordable budget, yet 44% of real
decisions still landed on a key the learner had never visited.

**The flush bucket is the acting player's own, never the opponent's.** Reading the opponent's real
flush status would be a clairvoyant feature: it would train beautifully and make `δ_peg`
meaningless, because the best responder it is measured against does not get to see it either.

**Everything is packed into one int64, and this module is the only place that knows the layout.**
§16.3's rule — owned here, destructured nowhere else — exists because v3 had the same seven fields
written out by hand in three places. Nothing was wrong with any copy; the failure mode is that
widening the key later updates one of them, and a bot then plays from one abstraction while the
trainer advises from another, with no error anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from version_4.src.rules.cards import RANKS
from version_4.src.rules.pegging import MAX_COUNT
from version_4.src.rules.seats import Seat

#: cards of the pile kept in the key, most recent last. The single largest size lever in §9.1's
#: list, and held at v3's value so M5's number is comparable.
PILE_TAIL = 4

#: cards a player holds at the start of the play
HELD = 4

#: nibble value standing for "no card here" — 15 is outside the 0-12 rank range
ABSENT = 0xF

#: bit offsets. The layout is an implementation detail of this module; nothing outside it may
#: assume an ordering, a width, or that the packing is a shift at all.
_SEAT = 0
_COUNT = 1
_OWN = 6
_TAIL = _OWN + 4 * 4
_OPP_LEFT = _TAIL + 4 * PILE_TAIL
_SAID_GO = _OPP_LEFT + 3
_FLUSH = _SAID_GO + 1

#: total bits the key occupies, which must stay inside an int64 for the table to index by it
WIDTH = _FLUSH + 1

#: the slot in a per-seat array. `Seat` refuses to be an index (§4.2), so the mapping is written
#: down once rather than inferred at each use.
SLOT: dict[Seat, int] = {Seat.PONE: 0, Seat.DEALER: 1}
SEATS: tuple[Seat, ...] = (Seat.PONE, Seat.DEALER)


@dataclass(frozen=True, slots=True)
class InfoKey:
    """
    What the acting player knows, under §9.1's abstraction.

    A readable view for tests, diagnostics and the trainer's reports (§13.3). The hot paths use the
    packed integer; this exists so that what the packing *means* is written down in one place and
    can be asserted against.
    """

    seat: Seat
    count: int
    own_ranks: tuple[int, ...]
    pile_tail: tuple[int, ...]
    opp_cards_left: int
    opp_said_go: bool
    flush_bucket: int

    def __repr__(self) -> str:
        own = ''.join(str(RANKS[r]) for r in self.own_ranks)
        tail = ''.join(str(RANKS[r]) for r in self.pile_tail)
        return (f'<{self.seat.name.lower()} count={self.count} own={own or "-"} '
                f'tail={tail or "-"} opp={self.opp_cards_left}'
                f'{" go" if self.opp_said_go else ""}'
                f'{" flush" if self.flush_bucket else ""}>')


def _nibbles(values, width: int, offset: int) -> int:
    """Pack up to `width` rank orders into nibbles, padding with `ABSENT`."""
    packed = 0
    for slot in range(width):
        rank = values[slot] if slot < len(values) else ABSENT
        packed |= (rank & 0xF) << (offset + 4 * slot)
    return packed


def pack(seat: Seat, count: int, own_ranks, pile_tail, opp_cards_left: int,
         opp_said_go: bool, flush_bucket: int) -> int:
    """
    The information set as a single integer.

    Args:
        own_ranks: the acting player's remaining ranks. **Sorted here**, not by the caller — the
            key is a set of cards and two callers ordering them differently would produce two keys
            for one information set, splitting the learner's data silently.
        pile_tail: the last `PILE_TAIL` cards played, oldest first, as a *sequence*. Order is kept
            because pairs read the immediate tail while runs read the last `k` order-insensitively,
            and a multiset cannot serve both (§9.1).
    """
    ordered = sorted(own_ranks)
    recent = list(pile_tail)[-PILE_TAIL:]
    return (SLOT[seat] << _SEAT
            | (count & 0x1F) << _COUNT
            | _nibbles(ordered, HELD, _OWN)
            | _nibbles(recent, PILE_TAIL, _TAIL)
            | (opp_cards_left & 0x7) << _OPP_LEFT
            | int(bool(opp_said_go)) << _SAID_GO
            | (flush_bucket & 0x1) << _FLUSH)


def unpack(packed: int) -> InfoKey:
    """The inverse of `pack` — the only sanctioned way to read a key's fields."""
    def read(offset: int, width: int) -> tuple[int, ...]:
        out = []
        for slot in range(width):
            rank = (packed >> (offset + 4 * slot)) & 0xF
            if rank != ABSENT:
                out.append(rank)
        return tuple(out)

    return InfoKey(
        seat=SEATS[(packed >> _SEAT) & 0x1],
        count=(packed >> _COUNT) & 0x1F,
        own_ranks=read(_OWN, HELD),
        pile_tail=read(_TAIL, PILE_TAIL),
        opp_cards_left=(packed >> _OPP_LEFT) & 0x7,
        opp_said_go=bool((packed >> _SAID_GO) & 0x1),
        flush_bucket=(packed >> _FLUSH) & 0x1,
    )


def flush_bucket(cards) -> int:
    """
    §9.1's flush signal, from real cards: whether the holding is all one suit.

    Derived in one place because it arrives by two routes — serving has four physical cards and
    simply looks, while training draws from a keep distribution that has no suits and reads
    `keep_flush` from the stage-1 solve (§6.3). Two derivations of one feature is how a trainer
    and a bot come to disagree about what they are keyed by.
    """
    return int(len({card.suit for card in cards}) == 1)


def pack_from_state(state, seat: Seat, flush: int = 0) -> int:
    """
    The acting seat's key, taken from a live `PlayState` (§3.2).

    Everything that consults a trained policy during play comes through here. `key.py` owning the
    only definition of the abstraction is what stops the serving path from hand-rolling its own.
    """
    other = seat.other
    return pack(
        seat=seat,
        count=state.total,
        own_ranks=[card.rank.order for card in state.hands[seat]],
        pile_tail=[card.rank.order for card in state.series],
        opp_cards_left=len(state.hands[other]),
        opp_said_go=not state.legal_plays(other) and bool(state.hands[other]),
        flush_bucket=flush,
    )


def space() -> int:
    """
    How many keys the layout can express — an upper bound, and a loose one.

    Quoted because §9.1 asks every key to state its size, and because the gap between this and the
    keys a trainer actually visits is the whole of v3's coverage problem: 5.8M visited at 2^30
    episodes against a space orders of magnitude larger, and 44% of real decisions still missing.
    """
    return 1 << WIDTH


def counts_by_ply() -> np.ndarray:
    """
    §9.1's growth table is a property of the key, so a candidate key re-measures it here.

    Left to I2 to populate; the incumbent's figures are recorded in §9.1 from v3's enumeration.
    """
    raise NotImplementedError('key growth measurement belongs to iteration milestone I2 (§18.4)')

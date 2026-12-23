"""
The packed game log (DESIGN.md §7.3), sized for ~10M games.

**Nine bytes a hand**, which is the entropy of a hand to within one bit:

| field                | count                       | bits |
| -------------------- | --------------------------- | ---- |
| the deal             | `C(52,6)·C(46,6)·40`        |  53  |
| both discards        | `C(6,2)²` = 225             |   8  |
| both play orders     | `(4!)²` = 576               |  10  |
|                      |                             |**71**|

At 12.7 hands a game that is ~114 bytes a game, so 10M games is **~1.2 GB** — the scale this
format exists for. A per-game index adds 8 bytes a game (~80 MB) and buys O(1) random access.

Three things are deliberately **not** stored, because all three are derivable and storing them
would multiply the file for nothing (§7.3.4's *re-derivable, not re-runnable*):

  * **awards and scores** — replaying the hand reproduces them exactly, which is what makes
    replay a standing test of the rules engine rather than a formality;
  * **who dealt** — it alternates (§3.1), so the game's first dealer settles every hand;
  * **the play interleaving** — the rules decide whose turn it is, so only each player's own
    ordering of their own four cards is free information. This is the field that makes 9 bytes
    reachable: recording eight decisions at two bits each would cost 16 bits where the realized
    orderings cost 10.

**Dealt order is normalized away.** A hand is a set, so the six cards are ranked as a combination
and everything downstream — the discard index, the play permutation — is defined against that
canonical order. A decoded `Deal` therefore holds sorted tuples rather than the order cards
happened to come off the deck, and reproduces identical awards, which is the property that
matters.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from itertools import combinations, permutations
from math import comb
from pathlib import Path

from version_4.src.game.driver import GameRecord, HandRecord, _seating
from version_4.src.rules.build import check, rules_digest
from version_4.src.rules.cards import DEALT, DECK, KEPT, Card
from version_4.src.rules.hand import TARGET, THROWN, Deal, play_hand
from version_4.src.rules.pegging import opening_state, play
from version_4.src.rules.seats import Player as Person
from version_4.src.rules.seats import Seat

#: bytes per hand. 71 bits of payload with one to spare.
HAND_BYTES = 9

#: bytes per game in the index: a uint32 hand offset, a uint16 hand count, a dealer flag, padding
GAME_BYTES = 8

MAGIC = b'CRIB4LOG'
FORMAT_VERSION = 1
HEADER_BYTES = 64

_INDEX = {card: position for position, card in enumerate(DECK)}
_THROWS = tuple(combinations(range(DEALT), THROWN))          # the 15 ways to throw 2 of 6
_THROW_INDEX = {choice: position for position, choice in enumerate(_THROWS)}
_ORDERS = tuple(permutations(range(KEPT)))                   # the 24 orderings of a keep
_ORDER_INDEX = {order: position for position, order in enumerate(_ORDERS)}

_STARTERS = len(DECK) - 2 * DEALT                            # 40 cards left to cut


# --- combinatorial ranking -----------------------------------------------------------------

def _rank(chosen: tuple[int, ...], universe: int) -> int:
    """Colex rank of a sorted subset — the standard bijection onto `0 .. C(universe,k)-1`."""
    return sum(comb(value, position + 1) for position, value in enumerate(sorted(chosen)))


def _unrank(index: int, size: int, universe: int) -> tuple[int, ...]:
    """The inverse of `_rank`."""
    out = []
    for position in range(size, 0, -1):
        value = position - 1
        while comb(value + 1, position) <= index:
            value += 1
        out.append(value)
        index -= comb(value, position)
    return tuple(reversed(out))


# --- one hand ------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PackedHand:
    """
    What a hand reduces to once everything derivable is dropped.

    `orders` is each player's four cards in the order they laid them — not the interleaved play
    sequence, which the rules recover (§3.2).
    """

    deal: Deal
    throws: dict[Seat, tuple[Card, ...]]
    orders: dict[Seat, tuple[Card, ...]]


def _keep_of(six: tuple[Card, ...], thrown: tuple[Card, ...]) -> tuple[Card, ...]:
    remaining = list(six)
    for item in thrown:
        remaining.remove(item)
    return tuple(remaining)


def pack_hand(deal: Deal, throws, plays: tuple[Card, ...]) -> bytes:
    """
    Reduce one hand to nine bytes.

    `plays` is the full interleaved sequence as it happened; only each player's own ordering
    survives, because the rules recover the interleaving.
    """
    pone_ids = sorted(_INDEX[c] for c in deal.pone)
    dealer_ids = sorted(_INDEX[c] for c in deal.dealer)

    left = [i for i in range(len(DECK)) if i not in set(pone_ids)]
    dealer_slots = tuple(sorted(left.index(i) for i in dealer_ids))
    after = [i for i in left if i not in set(dealer_ids)]

    value = _rank(tuple(pone_ids), len(DECK))
    value = value * comb(len(left), DEALT) + _rank(dealer_slots, len(left))
    value = value * _STARTERS + after.index(_INDEX[deal.starter])

    for seat, six in ((Seat.PONE, pone_ids), (Seat.DEALER, dealer_ids)):
        thrown = sorted(six.index(_INDEX[c]) for c in throws[seat])
        value = value * len(_THROWS) + _THROW_INDEX[tuple(thrown)]

    for seat, six_ids in ((Seat.PONE, pone_ids), (Seat.DEALER, dealer_ids)):
        six = tuple(DECK[i] for i in six_ids)
        keep = _keep_of(six, throws[seat])
        mine = [c for c in plays if c in keep]
        # A hand that ended early (§3.4) has cards nobody ever chose an order for. Complete the
        # ordering canonically: the decoder replays from the same scores, stops at the same
        # award, and never reaches the filler — so it costs no bits and carries no information.
        mine += [c for c in keep if c not in mine]
        value = value * len(_ORDERS) + _ORDER_INDEX[tuple(keep.index(c) for c in mine)]

    return value.to_bytes(HAND_BYTES, 'little')


def unpack_hand(blob: bytes) -> PackedHand:
    """Expand nine bytes back into a deal, two discards, and each player's ordering."""
    value = int.from_bytes(blob, 'little')

    orders = []
    for _ in range(2):
        value, index = divmod(value, len(_ORDERS))
        orders.append(_ORDERS[index])
    dealer_order, pone_order = orders

    throws_index = []
    for _ in range(2):
        value, index = divmod(value, len(_THROWS))
        throws_index.append(_THROWS[index])
    dealer_throw_slots, pone_throw_slots = throws_index

    value, starter_slot = divmod(value, _STARTERS)
    left_size = len(DECK) - DEALT
    value, dealer_rank = divmod(value, comb(left_size, DEALT))
    pone_ids = _unrank(value, DEALT, len(DECK))

    left = [i for i in range(len(DECK)) if i not in set(pone_ids)]
    dealer_ids = tuple(left[slot] for slot in _unrank(dealer_rank, DEALT, left_size))
    after = [i for i in left if i not in set(dealer_ids)]

    pone = tuple(DECK[i] for i in pone_ids)
    dealer = tuple(DECK[i] for i in dealer_ids)
    deal = Deal(pone=pone, dealer=dealer, starter=DECK[after[starter_slot]])

    throws = {
        Seat.PONE: tuple(pone[i] for i in pone_throw_slots),
        Seat.DEALER: tuple(dealer[i] for i in dealer_throw_slots),
    }
    keeps = {
        Seat.PONE: _keep_of(pone, throws[Seat.PONE]),
        Seat.DEALER: _keep_of(dealer, throws[Seat.DEALER]),
    }
    orders = {
        Seat.PONE: tuple(keeps[Seat.PONE][i] for i in pone_order),
        Seat.DEALER: tuple(keeps[Seat.DEALER][i] for i in dealer_order),
    }
    return PackedHand(deal=deal, throws=throws, orders=orders)


class Ordered:
    """
    A player that lays its cards in a recorded order (§11.1's protocol, §7.3.4's replay).

    "The next card in my order **that is legal**" rather than simply the next one, and the
    distinction only ever matters in the filler tail of a hand that ended early: for the cards
    actually laid, the next in order *was* legal, because that is what happened. The fallback
    keeps decoding total for orderings nothing will consume.
    """

    def __init__(self, packed: PackedHand):
        self._throws = packed.throws
        self._orders = {seat: list(cards) for seat, cards in packed.orders.items()}
        #: what was actually asked for, in order. A hand that stops early (§3.4) simply stops
        #: appending here, which is how the truncated play sequence is recovered without being
        #: stored: the filler tail is never requested, so it never lands in this list.
        self.laid: list[Card] = []

    def discard(self, seat: Seat, six: tuple[Card, ...]) -> tuple[Card, ...]:
        return self._throws[seat]

    def play(self, seat: Seat, state) -> Card:
        legal = state.legal_plays(seat)
        for card in self._orders[seat]:
            if card in legal:
                self._orders[seat].remove(card)
                self.laid.append(card)
                return card
        raise ValueError(f'{seat.name} has a recorded order with no legal card left')


def _reconstruct(packed_hands, first_dealer: Person, target: int):
    """Replay packed hands into full records, recovering awards and scores (§7.3.4)."""
    scores = {person: 0 for person in Person}
    dealer = first_dealer
    out = []
    for packed in packed_hands:
        seats = _seating(dealer)
        player = Ordered(packed)
        before = {seat: scores[person] for seat, person in seats.items()}
        result = play_hand(
            packed.deal, player.discard, player.play, scores=before, target=target
        )
        after = {person: result.scores[seat] for seat, person in seats.items()}
        out.append(HandRecord(
            dealer=dealer, deal=packed.deal, throws=packed.throws,
            plays=tuple(player.laid), awards=result.awards, scores_after=after,
        ))
        scores = after
        dealer = dealer.other
    return out, scores


def interleave(packed: PackedHand) -> tuple[Card, ...]:
    """
    The full play sequence, for inspection and tests.

    Not part of decoding — the rules recover the interleaving on their own (§3.2), which is why
    it was never stored. A hand that ended early returns the sequence it *would* have had; the
    prefix that actually happened is what replay stops at.
    """
    keeps = {
        seat: _keep_of(
            packed.deal.pone if seat is Seat.PONE else packed.deal.dealer, packed.throws[seat]
        )
        for seat in Seat
    }
    player = Ordered(packed)
    state = opening_state(keeps[Seat.PONE], keeps[Seat.DEALER])
    sequence: list[Card] = []
    while not state.is_done:
        chosen = player.play(state.turn, state)
        sequence.append(chosen)
        state, _ = play(state, chosen)
    return tuple(sequence)


# --- the file container ----------------------------------------------------------------------
#
# [ header 64 B ][ hand records, HAND_BYTES each ][ game index, GAME_BYTES each ]
#
# Hands are contiguous and fixed-width, so hand *i* is at a computable offset and the game index
# turns "game g" into "hands [offset, offset+count)" in one seek. At the 10M-game target that is
# 1.14 GB of hands plus 80 MB of index — the index is 7% overhead for O(1) random access, which
# §13's trainer needs to review one hand without decoding the file that contains it.

_HEADER = struct.Struct('<8sHBB8sQQ')
_ENTRY = struct.Struct('<IHBB')


@dataclass(frozen=True, slots=True)
class LogHeader:
    """What a log says about itself before any hand is read (§7.3.2)."""

    version: int
    rules: bytes
    games: int
    hands: int

    @property
    def bytes_per_hand(self) -> int:
        return HAND_BYTES


def write_games(path: Path | str, records) -> LogHeader:
    """
    Write games to a packed log.

    Streams the hands and buffers only the index, so memory is 8 bytes a game rather than the
    whole corpus — at 10M games that is 80 MB while the file itself is over a gigabyte.
    """
    path = Path(path)
    index = bytearray()
    hands = games = 0

    with path.open('wb') as handle:
        handle.write(bytes(HEADER_BYTES))                      # placeholder, rewritten below
        for record in records:
            first = record.hands[0].dealer if record.hands else Person.FIRST
            index += _ENTRY.pack(hands, len(record.hands), first is Person.FIRST, 0)
            for hand_record in record.hands:
                handle.write(pack_hand(hand_record.deal, hand_record.throws, hand_record.plays))
            hands += len(record.hands)
            games += 1
        handle.write(bytes(index))

        header = LogHeader(FORMAT_VERSION, rules_digest(), games, hands)
        handle.seek(0)
        handle.write(_HEADER.pack(
            MAGIC, FORMAT_VERSION, HAND_BYTES, 0, rules_digest(), games, hands
        ).ljust(HEADER_BYTES, b'\0'))
    return header


def read_header(path: Path | str) -> LogHeader:
    """Read and validate a log's header, including the rules build it was written under."""
    with Path(path).open('rb') as handle:
        magic, version, per_hand, _, rules, games, hands = _HEADER.unpack(
            handle.read(_HEADER.size)
        )
    if magic != MAGIC:
        raise ValueError(f'not a cribbage log: {path}')
    if version != FORMAT_VERSION or per_hand != HAND_BYTES:
        raise ValueError(f'log format v{version}/{per_hand}B, this build reads '
                         f'v{FORMAT_VERSION}/{HAND_BYTES}B')
    check(rules)                                               # §3.7: incomparable, not dated
    return LogHeader(version, rules, games, hands)


def read_game(path: Path | str, index: int, target: int = TARGET):
    """
    Read one game by position, without decoding the rest of the file.

    Two seeks and one short read: the index entry, then that game's contiguous hands. This is the
    access pattern §13's trainer has — review this hand, from a corpus far too large to hold.
    """
    header = read_header(path)
    if not 0 <= index < header.games:
        raise IndexError(f'game {index} of {header.games}')

    with Path(path).open('rb') as handle:
        handle.seek(HEADER_BYTES + header.hands * HAND_BYTES + index * GAME_BYTES)
        offset, count, dealer_is_first, _ = _ENTRY.unpack(handle.read(_ENTRY.size))
        handle.seek(HEADER_BYTES + offset * HAND_BYTES)
        blob = handle.read(count * HAND_BYTES)

    first_dealer = Person.FIRST if dealer_is_first else Person.SECOND
    packed = [unpack_hand(blob[i * HAND_BYTES:(i + 1) * HAND_BYTES]) for i in range(count)]
    hands, scores = _reconstruct(packed, first_dealer, target)
    winner = next((p for p, s in scores.items() if s >= target), None)
    return GameRecord(tuple(hands), scores, winner, first_dealer, None)


def read_games(path: Path | str, target: int = TARGET):
    """Every game in the log, in order."""
    header = read_header(path)
    for index in range(header.games):
        yield read_game(path, index, target=target)

"""
The game log (DESIGN.md §11.5).

Fixed-width records, one row per hand, in a numpy structured dtype. Fixed width is the point:
the file is `np.memmap`-able and every analysis is a vectorized numpy expression rather than a
parse loop. The dtype *is* the schema, so it is self-describing and needs no bespoke parser.

**Decisions are logged, not outcomes.** The deal and each choice go in; scores, the pegging
sequence and who took the go are recomputed by replaying through `game/driver.py`. Two benefits:
the log cannot drift out of agreement with the rules engine, and if a rules bug is ever fixed the
whole historical corpus is re-scored rather than discarded.

`points` and `score_before` are derivable too, and stored anyway — they make the common queries
a column read instead of a replay.
"""
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

#: One hand. See §11.5 for the field list.
#:
#: `discards` packs each seat's choice as a 4-bit index into `tables.DISCARD_PAIRS` over its own
#: sorted six cards, and `plays` packs eight 2-bit indices into `legal_plays()` at each decision.
#: Both refer to enumerations the rules engine owns, so a replay reconstructs the hand exactly
#: without the log having to describe the rules.
HAND_DTYPE = np.dtype([
    ('game_id', np.uint32),
    ('deal_id', np.uint32),
    ('hand_no', np.uint8),
    ('dealer_seat', np.uint8),
    ('cards', np.uint8, 13),      # dealer 6, non-dealer 6, starter
    ('discards', np.uint8),       # 4 bits per seat
    ('plays', np.uint16),         # 8 x 2 bits
    ('score_before', np.uint8, 2),
    ('points', np.uint8, 2),
])

BYTES_PER_HAND = HAND_DTYPE.itemsize

MAX_PLAYS = 8
PLAY_BITS = 2


def pack_plays(choices) -> int:
    """Eight 2-bit indices into `legal_plays()`, in play order."""
    packed = 0
    for slot, choice in enumerate(choices):
        if not 0 <= choice < 4:
            raise ValueError(f'play index {choice} does not fit in {PLAY_BITS} bits')
        packed |= int(choice) << (slot * PLAY_BITS)
    return packed


def unpack_plays(packed: int, count: int = MAX_PLAYS) -> list[int]:
    return [(int(packed) >> (slot * PLAY_BITS)) & 0b11 for slot in range(count)]


def pack_discards(non_dealer_slot: int, dealer_slot: int) -> int:
    for slot in (non_dealer_slot, dealer_slot):
        if not 0 <= slot < 15:
            raise ValueError(f'discard slot {slot} is not one of the 15 choices')
    return (int(dealer_slot) << 4) | int(non_dealer_slot)


def unpack_discards(packed: int) -> tuple[int, int]:
    """Returns `(non_dealer_slot, dealer_slot)`."""
    return int(packed) & 0xF, (int(packed) >> 4) & 0xF


@dataclass
class LogHeader:
    """
    What actually played, alongside the rows.

    Without it a corpus comparing "v3 vs v3" is uninterpretable six weeks later. The policy
    hashes are what make two runs distinguishable when the bot names are identical.
    """
    players: tuple[str, str]
    policy_hashes: tuple[str, str] = ('', '')
    target: int = 121
    seed: int = 0
    notes: str = ''

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def policy_hash(*arrays: np.ndarray) -> str:
    """A short content hash of the arrays that define a policy."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()[:16]


@dataclass
class GameLog:
    """Accumulates hand records and writes them as one `.npy` plus a json sidecar."""
    header: LogHeader
    rows: list = field(default_factory=list)

    def append(self, **fields) -> np.void:
        row = np.zeros((), dtype=HAND_DTYPE)
        for name, value in fields.items():
            row[name] = value
        self.rows.append(row)
        return row

    def to_array(self) -> np.ndarray:
        if not self.rows:
            return np.zeros(0, dtype=HAND_DTYPE)
        return np.stack(self.rows).astype(HAND_DTYPE)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.to_array())
        path.with_suffix('.json').write_text(self.header.to_json())

    def __len__(self) -> int:
        return len(self.rows)


def load(path: Path) -> tuple[np.ndarray, LogHeader]:
    path = Path(path)
    rows = np.load(path, mmap_mode='r')
    sidecar = path.with_suffix('.json')
    header = LogHeader(**json.loads(sidecar.read_text())) if sidecar.exists() else None
    if header is not None:
        header.players = tuple(header.players)
        header.policy_hashes = tuple(header.policy_hashes)
    return rows, header

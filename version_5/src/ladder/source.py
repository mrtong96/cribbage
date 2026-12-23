"""
Where a rung's play comes from: `board -> Served` (DESIGN.md §9.1, §11).

**This exists to be replaced, and the naive implementation is the point of it.** M16 needs a band
rung to serve the right board's policy and nothing more, so `Eager` reads the round files and holds
what they contain -- the identity operation. M17 owns whether that representation is affordable, and
the whole of its freedom is behind this one call.

**The number M17 is aimed at.** A board's play is 17.0M strategy cells. `head.unpacked` materialises
them as `float32`, so one board is **68 MB resident against 2.7 MB deflated on disk** -- the stored
form is `uint16` fixed point and the served form is not:

| | boards | resident | on disk |
| --- | --- | --- | --- |
| `s_h + s_v = 239` | 3 | 204 MB | 8 MB |
| `rem <= 12` | 2,977 | 202 GB | 8 GB |
| the full lattice | 14,641 | ~1 TB | 40 GB |

So there is a 25x saving available before any cleverness at all, simply by not widening what was
already stored narrow. `Bot._in_window` divides each row by its own sum when it serves, so
quantisation drift is absorbed there and a served row never had to be exact.

**One thing the naive version does anyway**, because it is waste rather than a trade: the window is
shared. `window.build` depends on `(size, plies)` and not on the board, so all 14,641 of them
enumerate the same 42,545 nodes -- holding one copy costs nothing and is not an optimisation M17
should have to discover.
"""
from __future__ import annotations

import pathlib

import numpy as np

from version_5.src.model import loop, window
from version_5.src.model.bot import Served
from version_5.src.rules.seats import SEAT_SLOTS
from version_5.src.rules.size import Size
from version_5.src.store import artifact


class Source:
    """
    The interface: a board in, that board's served model out.

    **Two halves, because a board-aware rung is two decisions.** `served` is the play, which `Bot`
    takes exactly where it takes a `Head`. `throws` is the discard the solve chose, one throw per
    isomorphism class per seat -- re-pricing it would mean `prospect.grid`, sixteen minutes a board,
    which is not something a ladder can do between hands.

    Subclasses decide what is held and in what form. Callers see only this, which is what lets M17
    change the representation without touching a rung, a bot or the ladder.
    """

    def served(self, board) -> Served:
        raise NotImplementedError

    def throws(self, board, seat) -> np.ndarray:
        raise NotImplementedError

    def has(self, board) -> bool:
        raise NotImplementedError

    def boards(self) -> tuple:
        raise NotImplementedError


def rounds_at(board, root=None) -> list[pathlib.Path]:
    """Every checkpointed round for one board, oldest first. Empty if it was never solved."""
    return sorted(loop.board_root(board, root).glob('round*.npz'))


def solved_boards(root=None) -> list[tuple[int, int]]:
    """
    Every board with at least one checkpointed round, read from the directory names.

    From the path rather than from the files' contents, because `loop.board_root` puts the position
    in the path precisely so a later run can *find* a solved board instead of naming it by hand
    (§6.7) -- and opening 14,641 files to ask what they are is the thing that naming avoids.
    """
    base = (artifact.RESOURCES if root is None else pathlib.Path(root)) / 'boards'
    if not base.is_dir():
        return []
    out = []
    for one in base.iterdir():
        parts = one.name.split('_')
        if one.is_dir() and len(parts) == 4 and parts[0] == 'p' and parts[2] == 'd':
            try:
                out.append((int(parts[1]), int(parts[3])))
            except ValueError:
                continue
    return sorted(out)


class Eager(Source):
    """
    Every board's play, resident, exactly as stored. **The identity implementation.**

    Loaded at construction rather than on demand, so a run either has what it needs or fails before
    the first game rather than in the middle of one. That is the right trade at three boards and the
    wrong one at three thousand, which is the whole of M17's brief.
    """

    __slots__ = ('size', 'root', 'plies', '_built', '_served', '_throws')

    def __init__(self, size: Size, boards, root=None, plies: int = window.PLIES,
                 report=None):
        self.size = size
        self.root = root
        self.plies = plies
        #: built once and handed to every `Served` -- see this module's docstring
        self._built = window.build(size, plies)
        self._served: dict = {}
        self._throws: dict = {}
        for at, board in enumerate(sorted(boards)):
            files = rounds_at(board, root)
            if not files:
                raise FileNotFoundError(
                    f'{tuple(board)} has no checkpointed rounds under '
                    f'{loop.board_root(board, root)}. A rung cannot serve a board nobody solved.')
            key = tuple(board)
            with np.load(files[-1]) as arrays:
                self._served[key] = Served.restored(size, arrays, plies, self._built)
                self._throws[key] = {seat: np.asarray(arrays[f'thrown_{seat.name.lower()}'])
                                     for seat in SEAT_SLOTS}
            if report is not None:
                report(at + 1, len(boards), key)

    def served(self, board) -> Served:
        got = self._served.get(tuple(board))
        if got is None:
            raise KeyError(
                f'{tuple(board)} is not in this source. A rung that falls back below its threshold '
                f'should be asking the fallback, not this (§5.2).')
        return got

    def throws(self, board, seat) -> np.ndarray:
        """That seat's chosen throw per isomorphism class, as `prospect.sweep` wrote it."""
        got = self._throws.get(tuple(board))
        if got is None:
            raise KeyError(f'{tuple(board)} is not in this source')
        return got[seat]

    def has(self, board) -> bool:
        return tuple(board) in self._served

    def boards(self) -> tuple:
        return tuple(sorted(self._served))

    @property
    def resident(self) -> int:
        """Bytes of served strategy held, which is the quantity M17 exists to reduce."""
        return sum(sum(one.nbytes for one in got.average() if one is not None)
                   for got in self._served.values())

    def __repr__(self) -> str:
        return (f'<eager source: {len(self._served)} board(s), '
                f'{self.resident / 1e9:.2f} GB resident>')

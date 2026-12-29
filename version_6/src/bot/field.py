"""
A field over files: the EV model resident, each board model mounted from disk when a hand needs it
(DESIGN.md §4.6b, M18).

**`Boarded` with what it holds changed, from models to a way to get one.** A board model is 0.59
GiB at `STANDARD` and loads in 0.6 s; a whole band resident is 0.59 GiB a board, which is the
residency problem version_5 §13.5 anticipated and M17 owns. A board only changes at a hand
boundary, so a person playing pays well under a second when the score moves into a board the band
covers, and nothing otherwise. The EV model and the `Layout` every mounted model shares are
resident, because the EV model answers everywhere the band does not.

**Dispatch is `Boarded`'s and is not restated**: `at` is the one place a board picks a model, so a
`Paged` field serves exactly what a resident one over the same files would.

**A missing artifact shows no board model rather than refusing the game** (version_5 §13.9). The
field is assembled from whatever a walk has written: no objective means no board model can be
read, so the field is the EV model alone and says so through `standing`.

**The final round is the last one written**, which is what M15's walk fields (§4.3r). A board the
walk is still training serves its last finished round, and `standing` names the round so a review
can say which one it read.
"""
import collections
import pathlib
import re
from dataclasses import dataclass

from version_6.src.bot.serving import SHARP
from version_6.src.bot.resolving import Resolving
from version_6.src.bot.solved import Boarded, Solved
from version_6.src.model import fitted, solver

#: a board model's file name, as `tools/board.named` writes it: anything suffixed is a sidecar
_NAME = re.compile(r'^(?P<prefix>.+)-b(?P<pone>\d{3})-(?P<dealer>\d{3})-r(?P<round>\d{2})$')

#: board models kept mounted at once. Two, because a hand boundary that moves the score between two
#: covered boards and back should not reload either
CACHE = 2


@dataclass(frozen=True, slots=True)
class Standing:
    """
    What answers at a board, and how far to trust it (version_5 §12.5, §4.3r).

    `kind` is `'board'` where a board model was solved there and `'fallback'` where the EV model
    answers for a board it was not solved at. `epsilon` is the board model's own `(pone, dealer)`
    exploitability in win probability, or `None` where none was recorded or none applies.
    """

    kind: str
    board: tuple
    name: str
    played: int = 0
    epsilon: tuple = None

    @property
    def solved(self) -> bool:
        return self.kind == 'board'


def finals(into, prefix: str = None) -> dict:
    """
    `{board: path}` for each board's last round written in `into`, under one walk's `prefix`.

    **One prefix, or it is refused**: two walks' models in one directory were solved against two
    objectives, and reading both under one would fail at the digest anyway -- but later, at
    whichever board a game happened to reach.
    """
    got, prefixes = {}, set()
    for path in pathlib.Path(into).glob('*.npz'):
        name = _NAME.match(path.stem)
        if name is None or (prefix is not None and name['prefix'] != prefix):
            continue
        prefixes.add(name['prefix'])
        board, played = (int(name['pone']), int(name['dealer'])), int(name['round'])
        if board not in got or played > got[board][0]:
            got[board] = (played, path)
    if len(prefixes) > 1:
        raise ValueError(f'{sorted(prefixes)} are all in {into}: name the walk to read')
    return {board: path for board, (_, path) in got.items()}


class Paged(Boarded):
    """
    `Boarded` over files: the board's model is mounted the first time a hand starts there.

    `paths` is `{board: model file}` and `table` is the absolute `W` those models were solved
    against, without which none of them can be read.
    """

    __slots__ = ('paths', 'table', 'plies', 'cache', '_mounted', '_standing')

    def __init__(self, paths: dict, blind: Solved, table, plies: int, cache: int = CACHE,
                 name: str = None, seed: int = 0, temperature: float = SHARP):
        super().__init__({}, blind, name=name, seed=seed, temperature=temperature)
        if paths and table is None:
            raise ValueError('board models are keyed to the objective they were solved against, '
                             'and without it none of them can be read')
        self.paths = {tuple(board): pathlib.Path(path) for board, path in paths.items()}
        self.table, self.plies, self.cache = table, plies, max(1, int(cache))
        self._mounted = collections.OrderedDict()
        self._standing = {}

    def at(self, state) -> Solved:
        """The board's own model, mounted if it is not, or the EV model where none was solved."""
        board = tuple(state.scores)
        return self.mounted(board) if board in self.paths else self.blind

    def mounted(self, board) -> Solved:
        """The model solved at `board`, from the cache or the disk. Least recently used goes."""
        board = tuple(board)
        if board in self._mounted:
            self._mounted.move_to_end(board)
            return self._mounted[board]
        path = self.paths[board]
        got = fitted.load(str(path), self.blind.got.size, plies=self.plies, board=board,
                          table=self.table)
        self._mounted[board] = Solved(got, layout=self.blind.head.layout, name=path.stem)
        while len(self._mounted) > self.cache:
            self._mounted.popitem(last=False)
        return self._mounted[board]

    def covers(self) -> tuple:
        """Every board a model exists for, mounted or not."""
        return tuple(sorted(self.paths))

    def standing(self, board) -> Standing:
        """Which model answers at `board`, which round of it, and its recorded `epsilon`."""
        board = tuple(board)
        if board not in self._standing:
            if board not in self.paths:
                self._standing[board] = Standing('fallback', board, self.blind.name)
            else:
                path = self.paths[board]
                read = fitted.read_epsilon(path, self.blind.got.size, board, self.table,
                                           self.plies)
                self._standing[board] = Standing(
                    'board', board, path.stem, int(_NAME.match(path.stem)['round']),
                    None if read is None else (read[0], read[1]))
        return self._standing[board]


def open_field(model_path, size, into=None, prefix: str = None, cache: int = CACHE,
               name: str = None) -> Paged:
    """
    The EV model at `model_path` with every board model a walk wrote into `into`.

    The walk's objective is read from `<prefix>-objective.npz` beside its models. Without it, or
    without `into`, the field is the EV model alone -- a real and usable state, since the EV model
    answers everywhere and a band only refines it.
    """
    was = fitted.load(str(model_path), size)
    #: the EV model plays the safe re-solve where its head is untrained (`bot/resolving.py`)
    blind = Resolving(was, layout=solver.Layout(size, was.plies), name=was.name)
    paths, table = {}, None
    if into is not None and pathlib.Path(into).is_dir():
        paths = finals(into, prefix)
        if paths:
            walk = _NAME.match(next(iter(paths.values())).stem)['prefix']
            objective = pathlib.Path(into) / f'{walk}-objective.npz'
            if objective.exists():
                table = fitted.load_objective(objective, size)
            else:
                paths = {}
    return Paged(paths, blind, table, was.plies, cache=cache,
                 name=name or (f'{was.name}+{len(paths)}' if paths else was.name))

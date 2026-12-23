"""
Assembling the advice a renderer shows, from whatever is on disk (DESIGN.md §12.6, §13.1).

**Missing artifacts degrade the advice rather than refuse the game.** version_3's rule, and it
matters more here: version_5's advice is assembled from several artifacts that arrive at different
times -- the EV model is one file and board-free, a board's `G` is written per board as the sweep
reaches it, and the fallback lattice is rebuilt as the band fills (§5.2). A session that demanded
all of them would be unusable until the sweep finished, which is the opposite of what §13.3 argues
for.

**What is board-free is built once; what is per board is built per hand.** The frozen tail, the
class representatives, the crib basis, the show table and the EV model's `Pegging` do not move, and
between them they cost seconds to assemble -- so a factory that rebuilt them at every hand boundary
would make the deal the slow part of a game. The board's own grid and its exploitability *do* move,
and those are what `__call__` looks up.
"""
from __future__ import annotations

import pathlib

import numpy as np

from version_5.src.ladder import rung as rungmod, source as sourcemod
from version_5.src.model import boundary as bnd, bulk as bulkmod, crib as cribmod
from version_5.src.model import loop, shows as showmod
from version_5.src.model.discard import Discard, Pegging
from version_5.src.model.tabular import Tabular
from version_5.src.rules.size import STANDARD, Size
from version_5.src.store import artifact
from version_5.src.trainer.advise import Both, Discarding, Playing, lattice_for, standing
from version_5.src.trainer.review import Doubt

#: the EV model's play contribution, board-free and the same for the whole lattice (§12.6)
EV_PEGGING = pathlib.Path('model') / 'ev_pegging.npz'

#: the EV model's own exploitability, in points -- the bar a discard outside the band is gated
#: against, since that is the unit the EV model optimised (§5.2, §12.5)
EV_EPSILON = 0.01845


def pegging_path(root=None) -> pathlib.Path:
    return (artifact.RESOURCES if root is None else pathlib.Path(root)) / EV_PEGGING


def ev_pegging(size: Size, root=None) -> Pegging | None:
    """The stored EV `Pegging`, or `None` where it has not been built for this size."""
    where = pegging_path(root)
    if not where.exists():
        return None
    got = artifact.load(where, requires=('pegging_pone', 'pegging_dealer'))
    if got['pegging_pone'].shape[0] != len(Pegging.restored(got.arrays, size).pone):
        return None
    return Pegging.restored(got.arrays, size)


class Advice:
    """
    A per-hand advisor factory: call it with `(board, dealer)` as `gui.session.Session` expects.

    `draws` is the whole latency budget for a lay, since the play has no closed form and is
    sampled (§12.6). §12.7 lets a post-game review be slow and wants a hint to be quick, so a
    renderer showing advice mid-hand passes a smaller number than one reviewing afterwards.
    """

    def __init__(self, size: Size = STANDARD, root=None, draws: int = 200, seed: int = 0,
                 plays: bool = True):
        self.size = size
        self.root = root
        self.draws = draws
        self.seed = seed
        self.plays = plays

        self.frozen = Tabular(size)
        self.frozen.train(bnd.TAIL[0], temperature=bnd.TAIL[1], seed=bnd.TAIL[2])
        self.hands = bulkmod.representatives(size)
        self.crib = cribmod.crib_for(size)
        self.tables = bulkmod.thrown_tables(size)

        pegging = ev_pegging(size, root)
        self.points = (None if pegging is None
                       else Discard(size, self.crib, pegging, showmod.table_for(size)))
        #: the surface a rollout values a hand's outcome through: solved where a board was solved,
        #: and §5.2's bootstrapped lattice everywhere else (§12.8)
        self.lattice = lattice_for(size, root=root)
        self.ev = self._ev()
        self._grids: dict = {}

    def _ev(self):
        """The EV model as an opponent for rollouts, or `None` if its board was never solved."""
        try:
            got = sourcemod.Eager(self.size, [(0, 0)], root=self.root)
        except Exception:
            return None
        if not got.has((0, 0)):
            return None
        return rungmod.Stored(self.size, (0, 0), got, self.frozen, self.hands)

    @property
    def available(self) -> bool:
        """Whether anything can be priced at all. A renderer checks this before offering advice."""
        return self.points is not None or self.ev is not None

    def grid(self, board):
        """This board's `G`, or `None` where it was solved before grids were written (§12.8)."""
        board = tuple(board)
        if board not in self._grids:
            try:
                self._grids[board] = loop.load_grid(loop.board_root(board, self.root))
            except Exception:
                self._grids[board] = None
        return self._grids[board]

    def __call__(self, board, dealer) -> Both:
        board = tuple(board)
        epsilon, doubt = standing(board, root=self.root)
        grid = self.grid(board)

        throwing = None
        if self.points is not None:
            throwing = Discarding(
                self.size, self.points, self.crib, grid=grid, board=board,
                epsilon=EV_EPSILON if grid is None else epsilon, doubt=doubt)

        playing = None
        if self.plays and self.ev is not None:
            player = self.ev.player(self.seed)
            playing = Playing(
                self.size,
                lambda six, seat: bulkmod.thrown_for(
                    self.size, six, self.ev.source.throws((0, 0), seat), self.hands, self.tables),
                player.choose, self.lattice.lattice, board=board, draws=self.draws,
                seed=self.seed, epsilon=epsilon,
                doubt=doubt if doubt is not Doubt.NONE else Doubt.SAMPLED,
                weights=player.bot._in_window)

        return Both(throwing, playing)

    def opponent(self, seed: int | None = None):
        """
        The EV model as a seat, or `None` where its board was never solved.

        **The right default opponent when advice is on**, and not only because it is stronger: a
        lay is priced by sampling the opponent's hand from the *model's* belief (§12.6), so a seat
        that is not the model can hold a keep the belief cannot explain and the play then goes
        unpriced (`trainer.rollout.Inconsistent`). Facing the model is what makes the advice
        available, which is a coupling worth knowing about rather than discovering.
        """
        return None if self.ev is None else self.ev.player(seed)

    def __repr__(self) -> str:
        got = [name for name, on in (('discard', self.points is not None),
                                     ('play', self.plays and self.ev is not None)) if on]
        return f'<advice: {", ".join(got) if got else "nothing available"}>'

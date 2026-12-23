"""
The state sweep: solving every board, in the order that makes each one exact (DESIGN.md §8, §5.7).

§5 solves one board and this solves all of them. The order is **descending `s_h + s_v`**, which is
§5.7's induction rather than a scheduling choice: a hand awards at least one point (§3.4), so every
successor has a strictly larger total and is already solved when a board is reached. That is what
makes a successor's value a constant instead of an estimate, and it rests on a rule rather than a
measurement (§4.8).

**It starts at the corner, and that is why it is worth starting at all.** The endgame is where the EV
fallback is worst -- version_4 measured the board-aware model at **+0.098** win rate per visit there
-- and it is also where a board is cheapest to check, because a hand usually ends the game and the
successors barely enter. Until the sweep has run, every `W` in this project comes from
`Lattice.affine`, which its own docstring calls a fixture: a straight line where a real `W` curves.
Replacing that fixture from the corner inward is the point.

**One solve fills two cells, and that makes §4.3's check structural.** A head values the *pone*, so a
solve at board `(p, d)` gives `W(p, d, PONE)` directly and `W(d, p, DEALER)` as one minus it. §4.3
says exactly this -- "one solve fixes a dealer and yields both seats", 14,641 solves for 29,282
states -- but §6.2 and §8.5 describe the two planes' agreement as an *independently computed* free
check, which version_4 held at 2e-14. **Both cannot be true.** Deriving is what is done here, because
§4.3's arithmetic is the one §8's whole 56-day budget is built on, and paying 2x for a check is not
affordable at that scale.

What replaces it is not nothing, and is arguably better:

  * **monotonicity** (§8.5) stays live -- `W` must rise in the hero's score and fall in the
    villain's, and a value written into the wrong cell breaks the ordering while barely moving any
    number;
  * **determinism** (§8.6) -- a board re-solves bit-identically, so a resumed surface is one run and
    not a mixture;
  * **§7.4's audit at the corner** -- play hands from a solved board under the model's own
    strategies and compare the empirical win rate to what it claimed. That is the check §8.5's
    antisymmetry was standing in for, it is direct where a hand ends the game, and it is the one
    that caught the zero-leaf bug at M12.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from version_5.src.model import loop as loopmod, window
from version_5.src.model.board import Lattice
from version_5.src.rules.seats import Seat, slot_of
from version_5.src.rules.size import Size
from version_5.src.store import artifact, checkpoint

#: why a board stopped, recorded per board because §8.6 says version_4 could not tell a converged
#: board from a capped one after the fact without re-solving it
MET, CAPPED = 'settled', 'rounds'

#: the sweep's defaults for one board. `ROUNDS` is a ceiling and not a plan -- boards near the
#: corner settle in three or four and boards further in take more, so the ceiling is what bounds a
#: band's cost while `SETTLED`/`PATIENCE` is what actually ends a board. `ITERATIONS` is a
#: `(base, cap)` pair for `loop.tighten`, which spends the larger budget only once the discard has
#: stopped moving faster than the head's own gap (§4.4)
ROUNDS, ITERATIONS = 16, (400, 800)
#: **Five rounds, not three.** A three-round window over an oscillating series catches a quiet patch
#: often enough to matter: it passed at `(119, 120)` and `(120, 119)` at eight and six rounds, where
#: the corner had taken fifteen to reach the same place. `met` now also requires the fixed-point gap
#: to be inside the bar, which is the condition the range could not see.
SETTLED, PATIENCE = 1e-3, 5


def live(size: Size) -> int:
    """How many scores are a board rather than a finished game (§3.4)."""
    return size.target


def diagonals(size: Size, top: int = None, count: int = None) -> list[list[tuple[int, int]]]:
    """
    Boards grouped by `s_h + s_v`, **descending** -- §5.7's order, as a list of independent sets.

    Boards on one diagonal are independent of each other: a successor has a strictly larger total,
    so no board on a diagonal is a successor of another and they can all read the same surface
    (§8.2). That, and not anything about the hardware, is what licenses solving them together.

    `top` starts lower down for a partial run and `count` takes only that many diagonals. §8.4 is
    why the unit is a diagonal and not a board: a half-finished diagonal is the dangerous state,
    because every board below it reads successors that were never written, and reads them silently.
    """
    n = live(size)
    got = []
    for total in range((n - 1) * 2, -1, -1):
        if top is not None and total > top:
            continue
        row = [(hero, total - hero) for hero in range(n)
               if 0 <= total - hero < n]
        if row:
            got.append(row)
        if count is not None and len(got) >= count:
            break
    return got


@dataclass(frozen=True, slots=True)
class Solved:
    """
    One board's result, with everything §8.6 says a run must be able to answer afterwards.

    version_4's workers "discarded the per-round movement trace and returned only a value and a
    round count", so a converged board and a capped one were indistinguishable without re-solving.
    The exit gaps, the round count and the reason are all here for that.

    **`value` is `BoardRound.against`, not `BoardRound.value`.** The two differ by which opponent
    the solved play was scored against: `value` prices it against the damped belief, which is a
    running average over the rounds before it, and `against` prices it against the keep joint this
    round's own throws induce. They agree at a fixed point, and away from one the belief lags. §5.7
    asks the lattice for the value of *the model a board would serve*, so it is `against` that goes
    in, and the difference between them is how far from the fixed point the board stopped.
    """

    board: tuple[int, int]
    #: the pone's win probability at this board -- `W(p, d, PONE)`, from `against`
    value: float
    pone: float
    dealer: float
    rounds: int
    stopped: str
    seconds: float = 0.0
    #: `(pone, dealer, value, against)` a round, which is what `spread` reads
    trace: tuple = field(default_factory=tuple)

    @property
    def pooled(self) -> float:
        return self.pone + self.dealer

    def spread(self, patience: int) -> float:
        """The range of `against` over the last `patience` rounds -- one of `met`'s two bars."""
        return loopmod.range_of([row[3] for row in self.trace], patience)

    def gap(self, patience: int) -> float:
        """
        The median `|W - against|` over the last `patience` rounds -- `met`'s other bar.

        Zero at a fixed point by construction, since the damped belief and the joint this round's
        throws induce are then the same distribution. So a non-zero value *proves* the loop has not
        reached one, which no movement proxy can do.
        """
        got = [abs(row[2] - row[3]) for row in self.trace[-patience:]]
        if len(got) < patience or any(one != one for one in got):
            return float('nan')
        return float(np.median(got))

    def met(self, settled: float, patience: int = PATIENCE) -> bool:
        """
        §5.9's bar for a *board*: the value has stopped moving **and** the loop is at its fixed
        point.

        **Not the head's exploitability**, which is what this asked first. `pone`/`dealer` are the
        gaps of one round's CFR solve, so they say the *play* converged against the belief it was
        handed -- and they are small from the first round at most boards, while the discard and the
        belief are still moving by whole percent.

        **And not the range of `against` alone**, which is what it asked next and which is how
        `(119, 120)` and `(120, 119)` were recorded as settled at eight and six rounds with
        `W - against` at 0.0037. A range is a movement proxy; §5.9's complaint is that a proxy can
        go small for the wrong reason, and a three-round window catching a quiet patch is exactly
        that reason. `loop.at_fixed_point` holds both conditions and this defers to it.
        """
        return loopmod.at_fixed_point([row[2] for row in self.trace],
                                      [row[3] for row in self.trace], settled, patience)

    def __repr__(self) -> str:
        return (f'<board {self.board}: W {self.value:.4f}, pone {self.pone:.5f} '
                f'dealer {self.dealer:.5f}, {self.rounds} round(s), {self.stopped}, '
                f'{self.seconds:.0f}s>')


def write(lattice: Lattice, board: tuple[int, int], value: float) -> None:
    """
    Put one solve's answer into **both** cells §4.3 says it fixes.

    `board` is `(pone score, dealer score)` and `value` is the pone's win probability, which is what
    a head reports. From the hero's side (§4.2) that is `W(p, d, PONE)`; the same hand seen by the
    dealer is `W(d, p, DEALER)`, and exactly one of them wins, so it is one minus it.

    The two writes are here rather than at the call site because getting them the wrong way round is
    §4.3's seat/role confusion -- the source of seven version_3 bugs -- and it should be possible to
    make that mistake in only one place.
    """
    p, d = board
    lattice.values[p, d, slot_of(Seat.PONE)] = value
    lattice.values[d, p, slot_of(Seat.DEALER)] = 1.0 - value


def solve(size: Size, frozen, board: tuple[int, int], lattice: Lattice, rounds: int = ROUNDS,
          iterations=ITERATIONS, settled: float = SETTLED, patience: int = PATIENCE,
          hands=None, **kw) -> Solved:
    """
    One board, through §5.8's board loop, as a record rather than a number.

    **Read-only in the lattice.** The answer comes back as a `Solved` and the caller writes it, which
    is what lets `sweep` hand every board on a diagonal the same *snapshot* (§8.2). A solve that
    wrote as it went would make a diagonal's answers depend on the order its boards were visited in,
    and §8.6 asks that a board re-solve bit-identically.

    `settled` and `patience` are the board's stopping rule, and `at_board` applies the same pair so
    that a board stops when it has settled rather than after the caller has paid for `rounds` of it.
    The epsilon stop is off here: `Solved.met` says why.
    """
    began = time.perf_counter()
    got = loopmod.at_board(size, frozen, board, lattice, rounds=rounds, iterations=iterations,
                           tolerance=0.0, spread=settled, patience=patience, hands=hands, **kw)
    last = got[-1]
    # `against` where a round has it -- see `Solved` -- and the belief-priced value on a round
    # restored from a checkpoint written before it existed, which is the only place it is `nan`
    value = last.against if last.against == last.against else last.value
    out = Solved(board, float(value), last.pone, last.dealer, len(got), CAPPED,
                 time.perf_counter() - began,
                 tuple((r.pone, r.dealer, r.value, r.against) for r in got))
    return replace(out, stopped=MET if out.met(settled, patience) else CAPPED)


def written_cells(seen) -> np.ndarray:
    """
    `[hero, villain, seat]` -- which lattice cells a set of solved **positions** has filled.

    Not the same array as `seen`, and the difference is the seat/role confusion §4.3 warns about.
    A solve at position `(pone p, dealer d)` writes `values[p, d, PONE]` *and*
    `values[d, p, DEALER]`, so the pone plane is masked by `seen` and the dealer plane by its
    transpose. Using `seen` for both -- which is the obvious thing and was the first version here --
    masks the dealer plane against the wrong positions.
    """
    seen = np.asarray(seen, dtype=bool)
    return np.stack([seen, seen.transpose(1, 0)], axis=2)


def monotone(lattice: Lattice, written=None) -> tuple[float, tuple]:
    """
    §8.5's live check: `W` rises in the hero's score and falls in the villain's.

    Returns the worst violation and where it is. **Worth more than it looks**: a value written into
    the wrong cell barely changes any number, so nothing about the *values* looks wrong -- and it
    breaks the ordering immediately.

    Only over cells that have been written, which a partial surface needs: an unwritten cell is zero
    and would read as a violation of everything.
    """
    n = live(lattice.size)
    worst, where = 0.0, ()
    got = lattice.values[:n, :n, :]
    # a written cell can legitimately hold zero, so `> 0` is a guess and the mask is the fact
    seen = written_cells(written)[:n, :n] if written is not None else got > 0.0
    for slot in range(got.shape[2]):
        plane, mask = got[:, :, slot], seen[:, :, slot]
        pair = mask[1:, :] & mask[:-1, :]
        drop = np.where(pair, plane[:-1, :] - plane[1:, :], 0.0)
        if drop.max(initial=0.0) > worst:
            worst = float(drop.max())
            at = np.unravel_index(int(drop.argmax()), drop.shape)
            where = ('hero', slot, (int(at[0]), int(at[1])))
        pair = mask[:, 1:] & mask[:, :-1]
        rise = np.where(pair, plane[:, 1:] - plane[:, :-1], 0.0)
        if rise.max(initial=0.0) > worst:
            worst = float(rise.max())
            at = np.unravel_index(int(rise.argmax()), rise.shape)
            where = ('villain', slot, (int(at[0]), int(at[1])))
    return worst, where


class Surface:
    """
    The lattice as far as it has been written, and **what** has been written (§8.3).

    The second half is not bookkeeping. A partial surface is mostly zeros, and a zero is a legal
    value, so "has this board been solved" cannot be asked of the values -- §8.5's checks need the
    mask and so does a resume, which must re-solve an unfinished diagonal rather than trust it.

    Carries the per-board records too, because §8.6 asks a run to be able to say afterwards which
    boards converged and which hit the round cap. version_4 could not: its workers returned a value
    and a round count and discarded the rest, so a converged board and a capped one were
    indistinguishable without re-solving.
    """

    __slots__ = ('size', 'lattice', 'seen', 'records')

    def __init__(self, size: Size, lattice: Lattice = None):
        self.size = size
        self.lattice = Lattice.of(size) if lattice is None else lattice
        self.seen = np.zeros((size.target, size.target), dtype=bool)
        self.records: dict = {}

    def put(self, got: Solved) -> None:
        """Write one board's answer into both cells §4.3 says it fixes, and record it."""
        write(self.lattice, got.board, got.value)
        p, d = got.board
        self.seen[p, d] = True
        self.records[got.board] = got

    def done(self, board) -> bool:
        return bool(self.seen[board[0], board[1]])

    @property
    def solved(self) -> int:
        return int(self.seen.sum())

    def unsolved(self, diagonal) -> list:
        return [board for board in diagonal if not self.done(board)]

    def capped(self) -> list:
        """Boards that stopped on the round cap rather than the tolerance (§8.6)."""
        return [got for got in self.records.values() if got.stopped == CAPPED]

    def check(self) -> dict:
        """§8.5's checks, over what has been written."""
        worst, where = monotone(self.lattice, self.seen)
        return {'monotone': worst, 'monotone_at': where,
                'antisymmetry': self.lattice.antisymmetry(self.seen),
                'solved': self.solved, 'capped': len(self.capped())}

    def arrays(self) -> dict:
        """What a checkpoint stores, which §6.7 says is enough to resume and not merely to read."""
        return {'values': self.lattice.values, 'seen': self.seen,
                'value': np.array([self.records[b].value for b in sorted(self.records)]),
                'board': np.array(sorted(self.records), dtype=np.int64).reshape(-1, 2),
                'gaps': np.array([[self.records[b].pone, self.records[b].dealer]
                                  for b in sorted(self.records)]).reshape(-1, 2),
                'rounds': np.array([self.records[b].rounds for b in sorted(self.records)],
                                   dtype=np.int64),
                'capped': np.array([self.records[b].stopped == CAPPED
                                    for b in sorted(self.records)], dtype=bool)}

    @classmethod
    def restored(cls, size: Size, arrays) -> 'Surface':
        """The inverse of `arrays`. A surface that cannot supply its own `W` has to be re-solved."""
        got = cls(size, Lattice(size, np.asarray(arrays['values'])))
        got.seen = np.asarray(arrays['seen'], dtype=bool)
        for at, board in enumerate(arrays['board']):
            key = (int(board[0]), int(board[1]))
            got.records[key] = Solved(key, float(arrays['value'][at]),
                                      float(arrays['gaps'][at, 0]), float(arrays['gaps'][at, 1]),
                                      int(arrays['rounds'][at]),
                                      CAPPED if bool(arrays['capped'][at]) else MET)
        return got

    def __repr__(self) -> str:
        return (f'<surface {self.solved:,}/{live(self.size) ** 2:,} boards, '
                f'{len(self.capped())} capped>')


GENERATOR = 'model.surface.sweep'

#: what a checkpoint must carry to be resumed from rather than merely read (§6.7, §8.3)
PROVIDES = ('values', 'seen', 'board', 'value', 'gaps', 'rounds', 'capped')


def digest_of(size: Size, spec: tuple = None, plies: int = None) -> str:
    """
    What a surface is keyed against: the size, the window, and the continuation it was solved over.

    A surface resumed against a different tail is a mixture of two games, and §6.7's whole complaint
    is that the significant failures are the silent ones -- this one would read as a slightly odd
    number in one corner of the lattice and nothing else.
    """
    return artifact.digest_of(size, spec, window.PLIES if plies is None else plies)


def board_root(board: tuple[int, int], boards):
    """
    Where one board's rounds are kept, or `None` for a run that does not keep them.

    `boards` is a path, or `True` for `loop.board_root`'s default tree. The `True` is here rather
    than at the call site because a bare path reads as "somewhere" and this decides between three
    things, one of which is off.
    """
    if boards is None or boards is False:
        return None
    return loopmod.board_root(board, None if boards is True else boards)


def sweep(size: Size, frozen, got: Surface = None, *, top: int = None, count: int = None,
          rounds: int = ROUNDS, iterations=ITERATIONS, settled: float = SETTLED,
          patience: int = PATIENCE, root=None, boards=None, policy: bool = False,
          spec: tuple = None, hands=None, workers: int = None, report=None, rounds_report=None,
          **kw) -> Surface:
    """
    §5.7's induction over every board, diagonal by diagonal, descending `s_h + s_v`.

    **The diagonal is the unit of work and of resume, not the board** (§8.4). Boards on one diagonal
    are independent -- a successor has a strictly larger total, so none is another's successor -- and
    the dangerous state is a half-finished diagonal, because every board below it reads successors
    that were never written, and reads them *silently*, from whatever the surface held before. So a
    diagonal is complete or not started as far as the boards below are concerned, and a run that
    stops inside one resumes by re-solving its unfinished boards.

    **Each diagonal reads a snapshot taken before any of it is written** (§8.2), which is what makes
    a parallel run give bit-identical answers to a serial one rather than merely similar ones. Here
    that costs a copy and buys nothing yet, because nothing on a diagonal reads what another board on
    it writes -- but the guarantee is about the order of writes, and the order of writes is exactly
    what a parallel version changes.

    `top` and `count` run a band rather than the lattice, which §8.7 says is a product and not a
    partial failure: what the sweep has reached is board-aware and the rest is EV-optimal, and the
    order already solves the endgame first -- the boards where that fallback is worst.

    **Two checkpoints, at two units, and both are wanted.** `root` keeps the surface a diagonal at a
    time, which is the unit the boards below can safely read. `boards` keeps each board's own rounds
    under `loop.board_root`, which is the unit a *kill* happens at: a standard board is around forty
    minutes a round and takes more rounds than three, so without it a stop costs the whole board.
    Pass a path for the tree, or `True` for the default one; leaving it `None` turns per-board
    checkpointing off, which is for a small size where a board is seconds. The two are independent
    -- a resumed surface re-solves an unfinished diagonal, and each board in it then resumes from
    its own last finished round rather than from zero.

    **`report` fires per board and `rounds_report` per round**, and a long run wants both. A board
    at the standard size is ten hours, so a sweep that reports only completions prints nothing about
    convergence for a third of a day -- and `at_board`'s own trajectory is the only place the
    movement proxies and `W - against` appear at all. Without this they are recoverable from the
    round files and nowhere else, which is a poor trade for one argument.

    `policy` writes the play into each round file beside the belief and the throws it was solved
    with, which is what makes a board's model servable rather than merely scored (§5.8). It is per
    round rather than per board -- an unconverged board's policy is still a policy, and whether a
    converged model is measurably stronger than an unconverged one is itself a question M16-19 will
    want to ask. The round file is deflated for it: 2.7 MB of play inside a 17.5 MB round, against
    34.1 MB and 91.4 MB stored flat.
    """
    got = Surface(size) if got is None else got
    board = None
    if root is not None:
        board = checkpoint.Checkpoint(root, keyed_to=digest_of(size, spec),
                                      generator=GENERATOR, requires=PROVIDES)

    for row in diagonals(size, top, count):
        total = row[0][0] + row[0][1]
        key = f'diagonal{total:04d}'
        if board is not None and board.done(key) and not got.unsolved(row):
            continue
        if board is not None and board.done(key):
            got = Surface.restored(size, board.restore(key).arrays)
            continue

        snapshot = Lattice(size, got.lattice.values.copy())
        for one in got.unsolved(row):
            # the same `spec` the checkpoint is keyed against: it identifies the tail, so it is what
            # a board's cached leaf pass is keyed against too (§6.7)
            watching = None if rounds_report is None else (
                lambda got, _board=one: rounds_report(_board, got))
            solved = solve(size, frozen, one, snapshot, rounds=rounds, iterations=iterations,
                           settled=settled, patience=patience, spec=spec, hands=hands,
                           workers=workers, policy=policy, root=board_root(one, boards),
                           report=watching, **kw)
            got.put(solved)
            if report is not None:
                report(solved, got)
        if board is not None:
            board.record(key, got.arrays(), extra={'diagonal': total, 'boards': len(row)})
    return got


#: Boards under `resources/boards` that were **not** solved for `W`, and whose stored value is
#: therefore not a win probability. `(0, 0)` is the EV model (§5.2): it was solved against
#: `Lattice.affine`, a stand-in for the point differential, so its value is an affine image of a
#: differential that happens to lie in `[0, 1]`. Nothing in the round file says so -- `__meta__`
#: carries a digest and no objective -- so until one does, the exclusion is named here rather than
#: detected, and a caller that wants it anyway passes `skip=()`.
OTHER_OBJECTIVE = frozenset({(0, 0)})


def restored(size: Size, base: Lattice = None, boards=None, root=None,
             skip=OTHER_OBJECTIVE) -> 'Surface':
    """
    Every board the sweep has finished **for `W`**, read back off its checkpoints into one `Surface`.

    **`base` is what the unsolved cells say**, and it is the argument because there is no safe
    default. `Lattice.of` is zeros apart from the decided edges, so a reader handed one values every
    unsolved board at "the game is already lost" -- which is not an error anywhere, it is a full
    surface of confident numbers. Callers pass §5.2's affine fixture or, better, `bootstrap.load`.

    The last round file is the board's answer and `Solved.value` records which column that is.
    Boards with a directory but no round yet are skipped rather than counted as solved.
    """
    from version_5.src.ladder import source as sourcemod

    skip = frozenset(tuple(one) for one in (skip or ()))
    got = Surface(size, Lattice.of(size) if base is None else base)
    for board in (sourcemod.solved_boards(root) if boards is None else boards):
        if tuple(board) in skip:
            continue
        files = sorted(loopmod.board_root(board, root).glob('round*.npz'))
        if not files:
            continue
        with np.load(files[-1]) as one:
            s = one['scalars']
        got.put(Solved(tuple(board), float(s[-1, 6]), float(s[-1, 1]), float(s[-1, 2]),
                       len(s), CAPPED, float(s[:, 5].sum()),
                       tuple((r[1], r[2], r[3], r[6]) for r in s)))
    return got


def values_of(got: 'Surface') -> dict:
    """`{board: the pone's win probability}` over what has been solved, for a caller that overrides."""
    return {board: one.value for board, one in got.records.items()}

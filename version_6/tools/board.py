"""
Train §4.3r's board-aware models, one shell at a time, and write each board (M15).

**It is `tools/fit.py` with a board and an opening**, and the two differences are the whole of
what a board model is. The board arrives as two readings of one win surface -- the absolute one
the sweep prices a keep with and the window-relative one the boundary cuts its lines on -- and
`model/alternate.py` restates onto the second itself, so this hands both over and does not
remember to. The opening is the EV model's own policy, which supplies the prior the first play
is solved against and is then replaced by that round's sweep.

**A board trains round after round while each round beats the one before it by `EDGE`**, and
round one's "before" is the EV model. The rule reads one more alternation round as one more
thing to pay for, and pays while it gains: §4.3r priced the walk at one round a board, and the
corner's first round gained so much from the pone seat that a second one is worth reading rather
than assuming. `--rounds` caps it and is unbounded by default; the model fielded from a board is
its **last** round, since a round that gained under `EDGE` is still one more round of the averaged
alternation, and the rule only decides whether the next one is bought. **The rule is not read
before `--min-rounds`** (`MINIMUM`, three), because rounds one to three swing too far to stop on.

**Boards are trained serially and the sweep takes the cores.** A board peaks near 11.6 GiB in
the parent before its workers take a copy of the spread apiece, so what binds here is memory and
not cores -- two boards at once would not fit where ten shards of one do.

**The walk is resumable at board granularity**, which is the grain interruptions actually happen
at: a board whose artifact is already written is skipped, so a stopped run is restarted with the
same command and picks up where it stopped. Shells are still walked in order, because the duel
that reads the stopping rule needs every successor of a board trained before that board is
fielded -- that ordering is the DAG's and this only has to not break it.

**The surface is an argument and `W_blind` is what it is pointed at.** §4.3r wants a board's
objective to read `W_aware` at its successors once the loop has been there, and for the first
shells the two are the same object: at needs `(1, 1)` every line is cut on its first award, so
only `W`'s saturated cells are ever read and whose surface they came from cannot matter. Where
it starts to matter is deeper than this walk has been, and a refreshed surface arrives here as
the same argument.

**Every reading isolates one board.** Both chairs field every settled board's final model and
differ only at the board being read -- round `r` against round `r - 1` while it trains, its final
round against the EV model once it has settled -- so a gain inherited from a successor is in
neither chair. Without that, the corner's pone edge reaches every game passing through it, every
board above would read as gaining, and each would buy a second round to find out it was not.

**The descent reads each settled board against the EV model, and is the walk's only stop**
(§4.3r): the walk goes on while `max(pone, dealer) >= 0.005` at any board in the shell -- a seat's
score over a half, from `ladder/pairs.seated`, so a seat that gains nothing cannot pay for one
that gains 1%. A board that trained one round has that reading already.

**The duel forks rather than spawns.** The field is every board model the walk has written --
85 to 239 MiB of spread apiece at `STANDARD` -- and a spawned worker would load its own copy of
all of them. Mounted once in the parent and forked, the arrays are shared pages that nobody
writes, and ten workers cost one field. Readings are written a board at a time beside the models,
so a stopped walk resumes its duel at the same grain it resumes its training.

**`epsilon` is recorded per seat per board, beside the edge and not instead of it** (§4.3r). It
is a convergence diagnostic -- whether 2,000 steps was enough at this board, since the ceiling
was derived at nil-nil and a near-target board has a sharper belief -- and it cannot be the stop,
because it holds the discard prior and would have ended the walk at its first board. It is read
off each round's solve after that round's model is written, so reading it cannot change what was
saved, and it is written as `<name>-epsilon.npz` keyed to the model's own digest, so it reads
back only against the board and objective it was measured at.
"""
import os

#: before numpy, and therefore before anything that imports it
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402 -- the cap above has to precede every one of these
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

#: run as a script, this file's own directory is what is importable and the repo root is not
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.solved import Boarded, Solved  # noqa: E402
from version_6.src.ladder import lattice, pairs  # noqa: E402
from version_6.src.model import alternate, fitted, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.store import parallel  # noqa: E402
from version_6.tools.fit import SIZES, sampled  # noqa: E402

#: where a round's `epsilon` is kept, now `model/fitted.py`'s so a reader below `tools` has it too
epsilon_path, record_epsilon, read_epsilon = (fitted.epsilon_path, fitted.record_epsilon,
                                              fitted.read_epsilon)

#: ten, because that is what this machine is allowed to take (§8.2)
WORKERS = 10

#: a seat's score over a half that keeps the walk going: `2p - 1 = 0.01`, 3.5 rating points,
#: the grain the questions this design still carries are asked at (§4.3r)
EDGE = 0.005

#: rounds every board trains before a gain under `EDGE` may stop it. The first rounds are not
#: monotone: at all three boards of shells 0 and 1 the dealer lost 0.046 to 0.060 in round two
#: and won 0.117 to 0.153 back in round three, so a stop read off round one or two is a stop read
#: off the oscillation rather than off convergence
MINIMUM = 3

#: pairs a board. §4.3r's error bar asks 1,300 at a 3.4% decisive rate and 5,600 at 14.3%, and
#: the rate from a near-target board is not known until it is played, so the larger
PAIRS = 5_600

#: the field the duel's workers play, set in the parent before the fork so that it is shared
#: rather than copied: `(boarded, base, mirror)`
_FIELD = None


def shell(size, deep: int) -> list:
    """
    The boards whose scores total `2 * (target - 1) - deep`, which is one step of the walk.

    Shell zero is `(target - 1, target - 1)` alone and shell `k` holds `k + 1` boards, so the
    walk's cost grows linearly in the depth and its total quadratically. **Descending, because a
    hand only ever raises the total**: every board a game reaches from here sits in a shell
    already walked, which is what makes a board-aware seat playable before the walk is finished.
    """
    most = size.target - 1
    total = 2 * most - deep
    return [(one, total - one) for one in range(max(0, total - most), min(most, total) + 1)]


def named(size: str, tag: str, board, played: int) -> str:
    """A board model's name, which carries its board because that is what fields it."""
    return f'{size}{tag}-b{board[0]:03d}-{board[1]:03d}-r{played:02d}'


def board_of(path) -> tuple:
    """The board a model answers for, read off its name, which is what `named` wrote it as."""
    pone, dealer = pathlib.Path(path).stem.rsplit('-b', 1)[1].split('-r')[0].split('-')
    return int(pone), int(dealer)


def takes(reading) -> bool:
    """Whether either seat of one `(pone, dealer)` reading scores `EDGE` or more over a half."""
    return any(one.score - 0.5 >= EDGE for one in reading)


def walks(readings) -> bool:
    """
    **The stopping rule for the descent**: whether any seat at any board in the shell takes `EDGE`.

    `readings` maps a board to its final round's `(pone, dealer)` reading against the EV model.
    Max over the seats and over the boards, never a mean over either: most of a shell is
    lopsided and nearly decided, and the two seats differ by 5.3x, so averaging stops the walk for
    reasons unrelated to the model.
    """
    return any(takes(got) for got in readings.values())


def _fought(job) -> tuple:
    """One shard of one board's duel, as `(board, seed, pone scores, dealer scores)`."""
    board, seed, many = job
    hero, base, mirror = _FIELD
    pone, dealer = pairs.seated(hero, (base, mirror), hero.blind.got.size, pairs=many,
                                seed=seed, board=board)
    return board, seed, pone.scores, dealer.scores


def _split(many: int, parts: int) -> list:
    """Where to cut `many` pairs into `parts` contiguous seed ranges, as evenly as they go."""
    edges = [(many * at) // parts for at in range(parts + 1)]
    return [(edges[at], edges[at + 1]) for at in range(parts) if edges[at + 1] > edges[at]]


def duel(hero: Boarded, bases, boards, many: int, seed: int, workers: int) -> dict:
    """
    `hero` against `bases` from every board in `boards`, as `{board: (pone, dealer)}`.

    `bases` is two instances of one rung, which `pairs.seated` needs for its third game. **All
    boards' shards go through one pool**, and shards take disjoint seed ranges, so a board's
    reading is the contiguous `seated` run from `seed` it reports, whatever the worker count.
    """
    global _FIELD
    base, mirror = bases
    _FIELD = (hero, base, mirror)
    jobs = [(board, seed + lo, hi - lo) for board in boards for lo, hi in _split(many, workers)]
    try:
        if workers > 1:
            with mp.get_context('fork').Pool(workers) as pool:
                done = pool.map(_fought, jobs, chunksize=1)
        else:
            done = [_fought(one) for one in jobs]
    finally:
        _FIELD = None
    held = {}
    for board, at, pone, dealer in sorted(done):
        got = held.setdefault(board, ([], []))
        got[0].extend(pone)
        got[1].extend(dealer)
    return {board: tuple(pairs.Observation(f'{hero.name}@{chair}', base.name, board,
                                           tuple(scores), seed)
                         for chair, scores in zip(('pone', 'dealer'), got))
            for board, got in held.items()}


class Walk:
    """
    One walk's fixed inputs and the board models it has finished, which every duel fields.

    **A reading isolates one board** (§4.3r). Both chairs field every finished board's final
    model and differ only at the board being read, so a gain inherited from a successor -- the
    corner's pone edge reaches every game that passes through it -- is in neither side and cannot
    keep a board training for a reason that is not the board.
    """

    def __init__(self, size, got, into, was, absolute, values, window, hands, opening):
        self.size, self.got, self.into, self.was = size, got, pathlib.Path(into), was
        self.absolute, self.values, self.window, self.hands = absolute, values, window, hands
        self.opening = opening
        self.prefix = f'{got.size}{got.tag}'
        self._blind = None
        #: `{board: Solved}` for every board whose rounds are settled, which is the field
        self.finals = {}
        self.trained = self.skipped = 0

    @property
    def blind(self) -> Solved:
        """
        The EV model, mounted on the layout every board model shares. **Built on first use**:
        a `STANDARD` layout is about 1.7 GiB and the first board trains before anything is read.
        """
        if self._blind is None:
            self._blind = Solved(self.was, layout=solver.Layout(self.size, self.was.plies),
                                 name=self.was.name)
        return self._blind

    def path(self, board, played: int, suffix: str = '') -> pathlib.Path:
        return self.into / f'{named(self.prefix, "", board, played)}{suffix}.npz'

    def model(self, board, played: int) -> Solved:
        """Round `played` at `board`, read back; round zero is the EV model's own policy."""
        path = self.path(board, played)
        got = fitted.load(str(path), self.size, plies=self.got.plies, board=board,
                          table=self.absolute)
        return Solved(got, layout=self.blind.head.layout, name=path.stem)

    def train(self, board, played: int) -> None:
        """Round `played` at `board`: opened from the EV model at one, resumed after it."""
        if self.path(board, played).exists() and not self.got.redo:
            self.skipped += 1
            return
        got, size, mark = self.got, self.size, time.perf_counter()

        def wrote(at: int, one, solve) -> None:
            name = named(self.prefix, '', board, at)
            model = fitted.of_round(name, size, one, solve, plies=got.plies, board=board,
                                    table=self.absolute, rounds=at, steps=got.steps,
                                    swept=0 if self.hands is None else len(self.hands))
            path = fitted.save(model, self.into / f'{name}.npz')
            pone, dealer, _ = record_epsilon(model, path, solve)
            print(f'  {board[0]:>3},{board[1]:<3} round {at}: value {one.value:+.4f}, '
                  f'moved {one.moved:.4f}, settled {one.settled:.4f}, epsilon '
                  f'{pone:.5f} / {dealer:.5f}, {time.perf_counter() - mark:7.1f}s -> {path}',
                  flush=True)

        if played == 1:
            start = {'opening': self.opening}
        else:
            prev = self.model(board, played - 1).got
            if prev.rounds != played - 1:
                raise SystemExit(f'{prev.name} says it is round {prev.rounds}, not {played - 1}')
            start = {'resume': (prev.counts, prev.rounds)}
        alternate.alternate(size, plies=got.plies, rounds=played, steps=got.steps,
                            hands=self.hands, table=self.absolute,
                            shifted=lattice.objective(self.values, size, board), board=board,
                            window=self.window, workers=got.workers, report=wrote, **start)
        self.trained += 1

    def _rung(self, board, model, name: str) -> Boarded:
        held = dict(self.finals)
        if model is not None:
            held[board] = model
        else:
            held.pop(board, None)
        return Boarded(held, self.blind, name=name)

    def read(self, board, played: int, against: int) -> tuple:
        """
        Round `played` at `board` against round `against` there (zero is the EV model), with
        every other board the same in both chairs. Written beside the model and read back.
        """
        suffix = '-gain' if against == played - 1 else f'-vs-r{against:02d}'
        path = self.path(board, played, suffix)
        if path.exists() and not self.got.redo:
            return pairs.load(str(path), self.size)
        hero = self._rung(board, self.model(board, played), f'r{played:02d}')
        base = self.model(board, against) if against else None
        bases = tuple(self._rung(board, base, f'r{against:02d}' if against else self.was.name)
                      for _ in range(2))
        count = parallel.allowed(min(self.got.workers, self.got.pairs))
        mark = time.perf_counter()
        got = duel(hero, bases, [board], self.got.pairs, self.got.duel_seed, count)[board]
        pairs.save(got, path, self.size)
        print(f'    duel {self.got.pairs:,} pairs on {count} worker(s), field covers '
              f'{len(hero.covers())} board(s), {(time.perf_counter() - mark) / 60:.1f} min',
              flush=True)
        return got

    def show(self, board, played: int, against: int, reading) -> None:
        pone, dealer = reading
        eps = read_epsilon(self.path(board, played), self.size, board, self.absolute,
                           self.got.plies)
        solved = 'epsilon not recorded' if eps is None else f'epsilon {eps[0]:.5f} / {eps[1]:.5f}'
        rival = f'r{against:02d}' if against else 'ev '
        print(f'  {board[0]:>3},{board[1]:<3} r{played:02d} vs {rival}'
              f'  pone {pone.score - 0.5:+.4f} +/- {pone.error:.4f}'
              f'   dealer {dealer.score - 0.5:+.4f} +/- {dealer.error:.4f}'
              f'   {pone.decisive + dealer.decisive:,} decisive of {2 * pone.pairs:,}'
              f'   {solved}{"  <-" if takes(reading) else ""}', flush=True)

    def settle(self, board):
        """
        **Train `board` round by round while each round beats the one before it by `EDGE`**,
        and return its final round's reading against the EV model -- `None` when not dueling.

        Round one is read against the EV model, which is the round before it. The final model is
        the **last round trained**, the one whose gain fell short included: the rule decides
        whether another round is worth paying for, and a round that gained under `EDGE` is still
        one more round of the averaged alternation.
        """
        cap, floor, played, reading = self.got.rounds, self.got.min_rounds, 0, None
        while True:
            played += 1
            self.train(board, played)
            if self.got.pairs <= 0:
                if played >= max(1, cap):
                    break
                continue
            reading = self.read(board, played, played - 1)
            self.show(board, played, played - 1, reading)
            if not takes(reading):
                if played >= floor:
                    break
                print(f'  {board[0]:>3},{board[1]:<3} under the edge at round {played}, trained '
                      f'on to the floor of {floor}', flush=True)
                continue
            if cap and played >= cap:
                print(f'  {board[0]:>3},{board[1]:<3} still gaining at the cap of {cap} '
                      'round(s)', flush=True)
                break
        self.finals[board] = self.model(board, played)
        if self.got.pairs <= 0 or played == 1:
            return reading
        reading = self.read(board, played, 0)
        self.show(board, played, 0, reading)
        return reading


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('model', help='the EV model: its policy opens every board and its prior '
                                   'is what the first play at each board is solved against')
    ask.add_argument('--surface', required=True,
                     help='a win surface as `ladder/lattice.py` sampled it, which is `W`')
    ask.add_argument('--size', default='cramped', choices=sorted(SIZES))
    ask.add_argument('--shells', type=int, default=0,
                     help='the most shells to walk, or 0 to walk until the edge stops it')
    ask.add_argument('--from-shell', dest='start', type=int, default=0,
                     help='the shell to start at, counting zero as the target corner; every '
                          'shell above it must already be settled on disk')
    ask.add_argument('--rounds', type=int, default=0,
                     help='the most alternation rounds a board, or 0 for as many as each gains '
                          f'{EDGE} over the last; with --pairs 0, the rounds to train')
    ask.add_argument('--min-rounds', dest='min_rounds', type=int, default=MINIMUM,
                     help='the rounds every board trains before the edge may stop it')
    ask.add_argument('--steps', type=int, default=2000)
    ask.add_argument('--deals', type=int, default=0,
                     help='deals a seat a round, or 0 for every deal (reduced sizes only)')
    ask.add_argument('--workers', type=int, default=WORKERS)
    ask.add_argument('--seed', type=int, default=5)
    ask.add_argument('--plies', type=int, default=5)
    ask.add_argument('--removal', action='store_true',
                     help='solve the play as one deck deals it, each seat\'s belief conditioned on '
                          'the other\'s cards (DESIGN.md §4.6b); name the run apart with --tag')
    ask.add_argument('--into', default='runs/boards')
    ask.add_argument('--tag', default='')
    ask.add_argument('--pairs', type=int, default=PAIRS,
                     help='duel pairs a reading, or 0 to train only')
    ask.add_argument('--duel-seed', dest='duel_seed', type=int, default=0)
    ask.add_argument('--boards', default='',
                     help='train only these boards of each shell walked, as `120-118,119-119`: '
                          'boards of one total never reach each other, so a shell can be split '
                          'across processes that share --into')
    ask.add_argument('--redo', action='store_true',
                     help='train and read boards already written, rather than read them back')
    got = ask.parse_args()
    if got.min_rounds < 1 or (got.rounds and got.rounds < got.min_rounds):
        ask.error(f'--min-rounds {got.min_rounds} must be at least one and no more than '
                  f'--rounds {got.rounds}')

    size = SIZES[got.size]
    into = pathlib.Path(got.into)
    into.mkdir(parents=True, exist_ok=True)
    hands = sampled(size, got.deals, got.seed)
    began = time.perf_counter()

    was = fitted.load(got.model, size)
    held = np.load(got.surface)
    drawn = lattice.Outcomes(size, held['joint'], held['first'], int(held['hands']))
    #: **one absolute table for the whole walk**, since `discard.value_under` indexes the real
    #: scores: what is per-board is the model and the boundary, not this (§4.3r)
    values = lattice.solved(drawn, drawn)
    absolute = lattice.objective(values, size)
    opening = {seat: was.counts[seat] for seat in (PONE, DEALER)}

    most = 2 * (size.target - 1) + 1
    last = most if got.shells <= 0 else min(most, got.start + got.shells)
    rounds = (f'up to {got.rounds}' if got.rounds else 'as many') + ' round(s) a board'
    if got.pairs > 0:
        rounds += f' and at least {got.min_rounds}'
    print(f'{got.size}: shells {got.start} to {last - 1} at most, '
          f'{"while a seat takes " + format(EDGE, ".3f") if got.pairs > 0 else "no duel"}, '
          f'{rounds} of {got.steps} steps, opening from {was.name!r} after '
          f'{was.rounds} round(s), surface {drawn.hands:,} hands', flush=True)

    window = alternate.window_of(size, got.plies, got.removal)
    print(f'  window built{", one deck" if got.removal else ""}, '
          f'{time.perf_counter() - began:.0f}s', flush=True)

    walk = Walk(size, got, into, was, absolute, values, window, hands, opening)
    write_objective(absolute, into, walk.prefix, size, got.surface)
    for deep in range(got.start):
        for board in shell(size, deep):
            walk.finals[board] = walk.model(board, settled_round(walk, board))
    only = {tuple(int(v) for v in one.split('-')) for one in got.boards.split(',') if one}
    for deep in range(got.start, last):
        boards = [board for board in shell(size, deep) if not only or board in only]
        if not boards:
            continue
        print(f'\nshell {deep}: {len(boards)} board(s) at total {sum(boards[0])}', flush=True)
        mark = time.perf_counter()
        readings = {board: walk.settle(board) for board in boards}
        print(f'  shell {deep} settled in {(time.perf_counter() - mark) / 3600:.2f} h',
              flush=True)
        if got.pairs <= 0:
            continue
        if not walks(readings):
            print(f'\nno seat at any board of shell {deep} takes {EDGE:.3f} over the EV model: '
                  'the walk stops', flush=True)
            break
        print(f'  a seat in shell {deep} takes {EDGE:.3f} or more over the EV model: the next '
              'shell is worth walking', flush=True)

    print(f'\n{walk.trained} round(s) trained, {walk.skipped} already written, '
          f'{(time.perf_counter() - began) / 3600:.2f} h', flush=True)


def objective_path(into, prefix: str) -> pathlib.Path:
    """Where a walk keeps the absolute `W` its board models were solved against."""
    return pathlib.Path(into) / f'{prefix}-objective.npz'


def write_objective(absolute, into, prefix: str, size, surface) -> pathlib.Path:
    """
    Write the walk's `W` beside its models unless the same table is already there.

    A reader outside the walk -- `bot/field.py` -- needs it to load any board model, and a table
    already written that differs is refused rather than overwritten: every model in the directory
    was keyed to the first one, and a second would orphan them silently.
    """
    path = objective_path(into, prefix)
    if path.exists():
        if not np.array_equal(fitted.load_objective(path, size), absolute):
            raise SystemExit(f'{path} holds another objective: the models beside it were solved '
                             'against that one, so this walk belongs in another directory')
        return path
    return fitted.save_objective(absolute, path, size, pathlib.Path(surface).name)


def settled_round(walk: Walk, board) -> int:
    """The last round written at a board above `--from-shell`, which is what settled it."""
    played = 0
    while walk.path(board, played + 1).exists():
        played += 1
    if not played:
        raise SystemExit(f'{walk.path(board, 1)} is missing: a shell above --from-shell is '
                         'fielded, and a gap would be read as the EV model taking nothing there')
    return played


if __name__ == '__main__':
    main()

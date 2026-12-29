"""
Shells 0 and 1 read again with the tail on the posterior (DESIGN.md §4.6b, `REACH`).

Every walk reading was taken before `REACH` became the default, so both chairs -- the board model
and the EV model it was measured against -- played the deck prior at five cards gone. Training
needs no redo: the solve's own tail always chose against the posterior. So each settled board's
final round is read against the EV model again exactly as `tools/board.py` read it -- the same
field (the boards settled before it), 5,600 pairs, duel seed 0 -- with today's `Solved`, and
the old `-vs-r00` reading on disk is set beside it pair for pair.

    python version_6/runs/shell-reach.py > version_6/runs/shell-reach.log
    python version_6/runs/shell-value.py <surface> version_6/runs/shell-reach.log
"""
import os

#: one BLAS thread a worker, set before numpy is imported, as `tools/board.py` does: the duel's
#: workers fork from this process and inherit its thread pools
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS')})

import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.solved import Boarded, Solved  # noqa: E402
from version_6.src.ladder import lattice, pairs  # noqa: E402
from version_6.src.model import fitted, solver  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402
from version_6.src.store import parallel  # noqa: E402
from version_6.tools.board import PAIRS, duel  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
INTO = RUNS / 'boards-removal'
SURFACE = RUNS / 'wblind-standard-removal-r16.npz'
#: the order the walk settled them in, each read with the ones before it in the field
BOARDS = ((120, 120), (119, 120), (120, 119))
ROUND = 5
WORKERS = 10


def paired(new, old) -> tuple:
    """New minus old score, per pair where both read the same deal, and its standard error."""
    a, b = np.asarray(new.scores, float), np.asarray(old.scores, float)
    if a.shape != b.shape:
        return float('nan'), float('nan')
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))


def main():
    began = time.perf_counter()
    held = np.load(SURFACE)
    drawn = lattice.Outcomes(S, held['joint'], held['first'], int(held['hands']))
    absolute = lattice.objective(lattice.solved(drawn, drawn), S)
    was = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    blind = Solved(was, layout=solver.Layout(S, was.plies), name=was.name)
    print(f'EV model {blind.name}, tail prior {blind.prior}; {PAIRS:,} pairs a board on {WORKERS} '
          f'workers, {time.perf_counter() - began:.0f}s to load', flush=True)
    finals = {}
    for board in BOARDS:
        stem = f'standard-removal-b{board[0]}-{board[1]}-r{ROUND:02d}'
        got = fitted.load(str(INTO / f'{stem}.npz'), S, plies=was.plies, board=board, table=absolute)
        model = Solved(got, layout=blind.head.layout, name=stem)
        hero = Boarded({**finals, board: model}, blind, name=f'r{ROUND:02d}')
        bases = tuple(Boarded(dict(finals), blind, name=was.name) for _ in range(2))
        mark = time.perf_counter()
        pone, dealer = duel(hero, bases, [board], PAIRS, 0,
                            parallel.allowed(min(WORKERS, PAIRS)))[board]
        pairs.save((pone, dealer), INTO / f'{stem}-vs-r00-reach.npz', S)
        print(f'  {board[0]:>3},{board[1]:<3} r{ROUND:02d} vs ev   pone {pone.score - 0.5:+.4f} +/- '
              f'{pone.error:.4f}   dealer {dealer.score - 0.5:+.4f} +/- {dealer.error:.4f}   '
              f'{pone.decisive + dealer.decisive:,} decisive of {2 * pone.pairs:,}   '
              f'{(time.perf_counter() - mark) / 60:.1f} min', flush=True)
        old_path = INTO / f'{stem}-vs-r00.npz'
        if old_path.exists():
            old_pone, old_dealer = pairs.load(str(old_path), S)
            for seat, new, old in (('pone', pone, old_pone), ('dealer', dealer, old_dealer)):
                diff, error = paired(new, old)
                print(f'      {seat}: deck tail read {old.score - 0.5:+.4f}; posterior minus deck '
                      f'{diff:+.4f} +/- {error:.4f}', flush=True)
        finals[board] = model
    print(f'done in {(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()

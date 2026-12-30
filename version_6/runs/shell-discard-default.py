"""
How much of a board's discard a default carries, for a "default plus per-hand overrides" format
(DESIGN.md §4.6b).

A board's discard is the board's `W` read over four distributions (`discard.value_under`): the
hand's show and the crib, which are exact and board-free; the opponent's show and its throws,
from the board's discard tables; and where the play leaves the board, its `spread` -- the one
part the board's trained pegging shapes. A default keeps `W` (it comes from the win surface, no
training) and replaces the trained parts with something shared:

  * `ev`      the EV model's own discard (points, no board at all) -- the baseline;
  * `count`   `W` with no pegging (the play leaves the board where it was) and r16's tables: a
              pure counting race, needing nothing trained at the board;
  * `<board>` `W` with another board's spread and tables -- one canonical board standing in;
  * `<board>+own tables`  that board's spread with the target's own tables, to split the two.

Each is scored on the target board's own valuation: how often it keeps what the board keeps,
and the `W` its choice gives up there (`regret`, in the units `W` is in) -- exact agreement
counts a near tie as a miss, the regret does not. `override` is the share of hands whose regret
passes a floor, which is what a per-hand dictionary of exceptions would have to store.

    python version_6/runs/shell-discard-default.py > version_6/runs/shell-discard-default.log
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
    'NUMBA_NUM_THREADS')})

import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.model import discard, fitted  # noqa: E402
from version_6.src.rules import deck  # noqa: E402
from version_6.src.rules.seats import PONE  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
BOARDS = {(120, 120): 5, (119, 120): 5, (120, 119): 5, (118, 120): 4}
CANONICAL = (120, 120)
HANDS = 800
FLOORS = (1e-6, 1e-4, 1e-3)

_SHARED = None


def path_of(board):
    name = f'standard-removal-b{board[0]}-{board[1]}-r{BOARDS[board]:02d}.npz'
    return RUNS / 'boards-removal' / name


def _install():
    global _SHARED
    held = np.load(RUNS / 'wblind-standard-removal-r16.npz')
    drawn = lattice.Outcomes(S, held['joint'], held['first'], int(held['hands']))
    absolute = lattice.objective(lattice.solved(drawn, drawn), S)
    was = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    deck.seed(17)
    deals = [deck.deal(S)[0] for _ in range(HANDS)]
    _SHARED = (absolute, was, deals)


def _flat_spread(got):
    """A spread whose every pair of keeps leaves the board where it was: no pegging at all."""
    cells = len(got.axes[0]) * len(got.axes[1])
    return (np.arange(cells + 1, dtype=np.int64), np.zeros(cells, dtype=np.uint16),
            np.ones(cells, dtype=np.float32))


def _target(board):
    absolute, was, deals = _SHARED
    room = discard.counting_room(S)
    mine = fitted.load(str(path_of(board)), S, board=board, table=absolute)
    hands = {seat: [d.pone if seat == PONE else d.dealer for d in deals] for seat in (0, 1)}
    own = {seat: [discard.split_values(S, h, seat, mine.pairs, mine.axes, room=room,
                                       tables=mine.tables[1 - seat], spread=mine.spread,
                                       table=mine.table, board=board) for h in hands[seat]]
           for seat in (0, 1)}
    rows = []

    def score(name, choose_one):
        for seat in (0, 1):
            same, regret = 0, []
            for hand, values in zip(hands[seat], own[seat]):
                pick = choose_one(hand, seat)
                best = max(values, key=values.get)
                same += pick == best
                regret.append(values[best] - values[pick])
            regret = np.array(regret)
            rows.append((name, seat, same / len(regret), float(regret.mean()),
                         [float(np.mean(regret > f)) for f in FLOORS]))

    def under(spread, tables):
        return lambda hand, seat: discard.choose(
            S, hand, seat, mine.pairs, mine.axes, room=room, tables=tables[1 - seat],
            spread=spread, table=mine.table, board=board)

    score('ev', lambda hand, seat: discard.choose(S, hand, seat, was.pairs, was.axes, room=room,
                                                  tables=was.tables[1 - seat]))
    score('count', under(_flat_spread(mine), was.tables))
    canonical = CANONICAL if board != CANONICAL else (119, 120)
    for other in BOARDS:
        if other == board:
            continue
        theirs = fitted.load(str(path_of(other)), S, board=other, table=absolute)
        score(f'{other[0]}-{other[1]}', under(theirs.spread, theirs.tables))
        if other == canonical:
            score(f'{other[0]}-{other[1]}+own tables', under(theirs.spread, mine.tables))
        del theirs
    return board, rows


def main():
    began = time.perf_counter()
    with mp.get_context('fork').Pool(len(BOARDS), initializer=_install) as pool:
        done = pool.map(_target, list(BOARDS), chunksize=1)
    _install()
    absolute = _SHARED[0]
    print(f'W ranges {absolute.min():+.3f} to {absolute.max():+.3f} (the units regret is in); '
          f'{HANDS} hands a seat, {(time.perf_counter() - began) / 60:.1f} min\n')
    for board, rows in done:
        print(f'{board[0]}-{board[1]}: each default against the board\'s own discard')
        print(f'   {"default":>22} {"seat":>6} {"same keep":>9} {"mean regret":>11}  '
              + '  '.join(f'override>{f:g}' for f in FLOORS))
        for name, seat, same, regret, over in rows:
            print(f'   {name:>22} {"pone" if seat == PONE else "dealer":>6} {same:9.3f} '
                  f'{regret:11.6f}  ' + '  '.join(f'{o:13.3f}' for o in over))
        print(flush=True)


if __name__ == '__main__':
    main()

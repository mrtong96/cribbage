"""
End-game discard rules over board-free tables, against the boards' own discards (DESIGN.md
§4.6b): whether an argmax over the EV model's per-phase numbers, with a rule or two about the
board, carries the board models' choices.

Every split of the six gets numbers that need nothing trained at a board: its hand's show over
the cut (exact: min, mean, the chance it reaches a total), its crib's, and the EV model's pegging
differential for that keep (`discard.terms_for` on r16). `need` is what the seat still wants for
121 at the deal. The rules, each an argmax:

  * `ev`               the EV model's choice (points), the baseline;
  * `peg`              the best pegging differential;
  * `reach`            the best chance the show reaches `need`, ties to the pegging;
  * `guard>peg`        among splits whose **minimum** show already reaches `need`, the best pegging;
                       where none does, the EV choice (the rule this asks about);
  * `guard>peg/reach`  the same, falling back on `reach` rather than the EV choice;
  * the dealer's `guard` read as the hand alone, and as hand plus the crib's minimum (`+crib`),
    since the crib is the dealer's too and counts last.

Scored on each board's own valuation, as `shell-discard-default.py` scores its defaults.

    python version_6/runs/shell-discard-rules.py > version_6/runs/shell-discard-rules.log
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
HANDS = 800
FLOOR = 1e-4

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


def _features(terms, seat):
    """Per split: pegging, show min and reach curve, crib min, and the EV value."""
    ev = discard.value_of(terms, seat)
    out = []
    for one, value in zip(terms, ev):
        show = np.asarray(one.own_show)
        crib = np.asarray(one.crib)
        out.append({'split': (one.keep, one.throw), 'peg': float(one.pegging), 'ev': float(value),
                    'show_min': int(np.flatnonzero(show)[0]), 'crib_min': int(np.flatnonzero(crib)[0]),
                    'reach': np.cumsum(show[::-1])[::-1]})
    return out


def _rules(features, seat, need):
    def best(pool, key):
        return max(pool, key=key)['split']

    def reach_of(one):
        return float(one['reach'][need]) if need < one['reach'].shape[0] else 0.0
    picks = {'ev': best(features, lambda f: f['ev']),
             'peg': best(features, lambda f: f['peg']),
             'reach': best(features, lambda f: (reach_of(f), f['peg']))}
    for name, floor in (('', lambda f: f['show_min']),
                        ('+crib', lambda f: f['show_min'] + (f['crib_min'] if seat != PONE else 0))):
        if seat == PONE and name:
            continue
        safe = [f for f in features if floor(f) >= need]
        picks[f'guard{name}>peg'] = (best(safe, lambda f: f['peg']) if safe else picks['ev'])
        picks[f'guard{name}>peg/reach'] = (best(safe, lambda f: f['peg']) if safe else picks['reach'])
        picks[f'guard{name} fires'] = bool(safe)
    return picks


def _target(board):
    absolute, was, deals = _SHARED
    room = discard.counting_room(S)
    mine = fitted.load(str(path_of(board)), S, board=board, table=absolute)
    rows = []
    for seat in (0, 1):
        need = S.target - board[seat]
        tally = {}
        fires = []
        for deal in deals:
            hand = deal.pone if seat == PONE else deal.dealer
            values = discard.split_values(S, hand, seat, mine.pairs, mine.axes, room=room,
                                          tables=mine.tables[1 - seat], spread=mine.spread,
                                          table=mine.table, board=board)
            top = max(values, key=values.get)
            terms = discard.terms_for(S, hand, seat, was.pairs, was.axes, room=room,
                                      tables=was.tables[1 - seat])
            picks = _rules(_features(terms, seat), seat, need)
            fires.append(picks.pop('guard fires'))
            picks.pop('guard+crib fires', None)
            for name, pick in picks.items():
                got = tally.setdefault(name, [0, []])
                got[0] += pick == top
                got[1].append(values[top] - values[pick])
        for name, (same, regret) in tally.items():
            regret = np.array(regret)
            rows.append((seat, need, name, same / HANDS, float(regret.mean()),
                         float(np.mean(regret > FLOOR))))
        rows.append((seat, need, 'guard fires on', float(np.mean(fires)), float('nan'), float('nan')))
    return board, rows


def main():
    began = time.perf_counter()
    with mp.get_context('fork').Pool(len(BOARDS), initializer=_install) as pool:
        done = pool.map(_target, list(BOARDS), chunksize=1)
    print(f'{HANDS} hands a seat; regret in win probability on the board\'s own valuation; '
          f'override = regret > {FLOOR:g}; {(time.perf_counter() - began) / 60:.1f} min\n')
    for board, rows in done:
        print(f'{board[0]}-{board[1]}')
        print(f'   {"seat":>6} {"need":>4} {"rule":>22} {"same keep":>9} {"mean regret":>11} '
              f'{"override":>8}')
        for seat, need, name, same, regret, over in rows:
            if name == 'guard fires on':
                print(f'   {"pone" if seat == PONE else "dealer":>6} {need:>4} {name:>22} '
                      f'{same:9.3f}   (share of hands with a split whose minimum show reaches need)')
                continue
            print(f'   {"pone" if seat == PONE else "dealer":>6} {need:>4} {name:>22} {same:9.3f} '
                  f'{regret:11.5f} {over:8.3f}')
        print(flush=True)


if __name__ == '__main__':
    main()

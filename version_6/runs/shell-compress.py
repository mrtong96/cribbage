"""
How the settled board models' play differs from the EV model's, and what that says about formats
for storing many of them (DESIGN.md §4.6b): the first look at compressing the end-game strategies
and decision values across boards.

Every number is **weighted by how often the EV model's own self-play reaches the decision**: a
row of the window strategy -- one acting class at one node -- counts by its mover's reach times
the opponent's total reach there. The EV model's reach is the common yardstick, so boards are
compared on one axis.

  1. strategy: each board's total-variation distance from the EV model's mixture, per row, and
     how much of play sits in rows that moved by more than a threshold;
  2. across boards: the weighted Gram matrix of the boards' deltas from the EV model -- their
     cosines, and how much of their energy a shared basis of k directions holds;
  3. a sparse delta format: rows moved past a threshold kept, the rest read from the EV model --
     what it costs and what it drops;
  4. decision values: each board's `pairs` (its pegging value per pair of keeps, in its own `W`)
     against the EV model's points, as an affine map plus a residual.

    python version_6/runs/shell-compress.py > version_6/runs/shell-compress.log
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})

import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.jit import cfr  # noqa: E402
from version_6.src.model import alternate, fitted, solver, window  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
BOARDS = {(120, 120): 5, (119, 120): 5, (120, 119): 5, (118, 120): 4}
THRESHOLDS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


@njit(cache=True)
def row_stats(order, leafy, turn, off, wid, acts_n, reg_at, steps, reach, ev, board,
              weight_out, tv_out, flip_out):
    """Per acting row: its play weight, the TV distance board-vs-EV, and whether the mode moved."""
    row = 0
    for k in range(order.shape[0]):
        index = order[k]
        cols = acts_n[index]
        if leafy[index] or cols == 0:
            continue
        mine = turn[index]
        other = 0.0
        for c in range(wid[index, 1 - mine]):
            other += reach[1 - mine, off[index, 1 - mine] + c]
        base = reg_at[index]
        for c in range(wid[index, mine]):
            at = base + c * cols
            tv = 0.0
            best_e, best_b, arg_e, arg_b = -1.0, -1.0, -1, -1
            for s in range(cols):
                if steps[at + s] < 0:
                    continue
                tv += abs(board[at + s] - ev[at + s])
                if ev[at + s] > best_e:
                    best_e, arg_e = ev[at + s], s
                if board[at + s] > best_b:
                    best_b, arg_b = board[at + s], s
            weight_out[row] = reach[mine, off[index, mine] + c] * other
            tv_out[row] = 0.5 * tv
            flip_out[row] = arg_e != arg_b
            row += 1
    return row


@njit(cache=True)
def row_ids(order, leafy, turn, wid, acts_n, reg_at, rows, out_at, out_n):
    """Where each acting row's actions sit in `sigma`, and how many there are."""
    row = 0
    for k in range(order.shape[0]):
        index = order[k]
        cols = acts_n[index]
        if leafy[index] or cols == 0:
            continue
        for c in range(wid[index, turn[index]]):
            out_at[row] = reg_at[index] + c * cols
            out_n[row] = cols
            row += 1
    return row


def main():
    began = time.perf_counter()
    was = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    layout = solver.Layout(S, window.PLIES)
    flat = solver.Flat(layout)
    f = flat
    prior = alternate.priors_of({seat: was.tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    ev = np.ascontiguousarray(was.sigma, dtype=np.float64)
    reach = np.zeros((2, flat.total))
    buf_m = np.zeros(int(flat.wid.max()) + 1)
    buf_t = np.zeros_like(buf_m)
    cfr.forward(f.order, f.leafy, f.turn, f.off, f.wid, f.acts_n, f.reg_at, f.steps, ev,
                f.kid_at, f.kid_n, f.kid_to, f.kid_slot, f.kid_carry,
                f.pass_to, f.reset_to, f.pass_carry, f.reset_carry, f.goflag,
                f.carry_at, f.carry_n, f.carry_row, f.carry_to,
                reach, prior[PONE], prior[DEALER], f.root, buf_m, buf_t)
    rows_total = int(sum(int(f.wid[i, f.turn[i]]) for i in range(len(f.order))
                         if not f.leafy[i] and f.acts_n[i] > 0))
    at = np.zeros(rows_total, dtype=np.int64)
    n_acts = np.zeros(rows_total, dtype=np.int64)
    row_ids(f.order, f.leafy, f.turn, f.wid, f.acts_n, f.reg_at, rows_total, at, n_acts)
    print(f'layout, flat and the EV model\'s reach in {time.perf_counter() - began:.0f}s: '
          f'{rows_total:,} acting rows over {ev.size:,} strategy entries', flush=True)

    weight = np.zeros(rows_total)
    reachable = None
    deltas, names, tvs = [], [], {}
    print('\n1. strategy against the EV model, weighted by its own play (rows reached: '
          'see below)', flush=True)
    print(f'{"board":>9} {"mean TV":>8} {"argmax moved":>12} ' +
          ' '.join(f'{"TV>" + format(t, "g"):>9}' for t in THRESHOLDS) + '   (share of play)')
    for board, played in BOARDS.items():
        path = RUNS / 'boards-removal' / f'standard-removal-b{board[0]}-{board[1]}-r{played:02d}.npz'
        sigma = np.ascontiguousarray(np.load(path)['sigma'], dtype=np.float64)
        tv = np.zeros(rows_total)
        flip = np.zeros(rows_total, dtype=np.bool_)
        row_stats(f.order, f.leafy, f.turn, f.off, f.wid, f.acts_n, f.reg_at, f.steps, reach,
                  ev, sigma, weight, tv, flip)
        if reachable is None:
            reachable = weight > 0
            print(f'          rows the EV model reaches: {int(reachable.sum()):,} of {rows_total:,} '
                  f'({reachable.mean():.1%}); total play weight {weight.sum():.3f}', flush=True)
        share = weight / weight.sum()
        tvs[board] = tv
        print(f'{board[0]:>4}-{board[1]:<4} {share @ tv:8.4f} {share @ flip:12.4f} ' +
              ' '.join(f'{share[tv > t].sum():9.4f}' for t in THRESHOLDS), flush=True)
        deltas.append((sigma - ev).astype(np.float32))
        names.append(f'{board[0]}-{board[1]}')
        del sigma

    print('\n   rows moved, by count among reached rows / among all rows:')
    for board, tv in tvs.items():
        print(f'   {board[0]}-{board[1]}: ' + ', '.join(
            f'>{t:g} {np.mean(tv[reachable] > t):.3f}/{np.mean(tv > t):.3f}' for t in THRESHOLDS))

    # 2. across boards: the weighted Gram of the deltas
    per_entry = np.repeat(weight / weight.sum(), n_acts).astype(np.float32)
    order_entries = np.empty(int(n_acts.sum()), dtype=np.int64)
    pos = 0
    for a, n in zip(at, n_acts):
        order_entries[pos:pos + n] = np.arange(a, a + n)
        pos += n
    gram = np.zeros((len(deltas), len(deltas)))
    for i in range(len(deltas)):
        di = deltas[i][order_entries]
        for j in range(i, len(deltas)):
            dj = deltas[j][order_entries]
            gram[i, j] = gram[j, i] = float(np.dot(per_entry * di, dj))
    norm = np.sqrt(np.diag(gram))
    print('\n2. the boards\' deltas from the EV model, weighted by play: cosines')
    print('          ' + ' '.join(f'{n:>8}' for n in names))
    for i, n in enumerate(names):
        print(f'{n:>9} ' + ' '.join(f'{gram[i, j] / (norm[i] * norm[j]):8.3f}'
                                    for j in range(len(names))))
    eig = np.sort(np.linalg.eigvalsh(gram))[::-1]
    print('   energy a shared basis of k directions holds: ' + ', '.join(
        f'k={k} {eig[:k].sum() / eig.sum():.3f}' for k in range(1, len(eig) + 1)))

    # 3. a sparse delta format
    full = ev.size * 2
    print(f'\n3. sparse delta from the EV model, per board: a row is kept where its TV passes the '
          f'threshold (index 4 B + 2 B an action), else read from the EV model; a full board '
          f'sigma at 16 bits is {full / 2**20:.0f} MiB')
    print(f'{"board":>9} ' + ' '.join(f'{"TV>" + format(t, "g"):>22}' for t in THRESHOLDS))
    for board, tv in tvs.items():
        share = weight / weight.sum()
        cells = []
        for t in THRESHOLDS:
            keep = tv > t
            size = (4 * keep.sum() + 2 * n_acts[keep].sum()) / 2**20
            dropped = share[~keep] @ tv[~keep]
            cells.append(f'{size:7.1f} MiB, err {dropped:.4f}')
        print(f'{board[0]:>4}-{board[1]:<4} ' + ' '.join(f'{c:>22}' for c in cells), flush=True)
    print('   (err: the play-weighted TV the dropped rows still carry -- what a reader of the '
          'compressed board gets wrong, on average, a decision)')

    # 4. decision values: pairs against the EV model's
    ev_pairs = np.asarray(was.pairs, dtype=np.float64)
    joint = np.outer(prior[PONE], prior[DEALER])
    joint /= joint.sum()
    live = joint > 0
    print('\n4. decision values: each board\'s `pairs` (its W) as a + b x the EV model\'s points, '
          'fitted by play weight over pairs of keeps')
    for board, played in BOARDS.items():
        path = RUNS / 'boards-removal' / f'standard-removal-b{board[0]}-{board[1]}-r{played:02d}.npz'
        mine = np.asarray(np.load(path)['pairs'], dtype=np.float64)
        x, y, w = ev_pairs[live], mine[live], joint[live]
        xm, ym = w @ x, w @ y
        b = (w @ ((x - xm) * (y - ym))) / (w @ ((x - xm) ** 2))
        a = ym - b * xm
        resid = y - (a + b * x)
        spread = np.sqrt(w @ (y - ym) ** 2)
        print(f'   {board[0]}-{board[1]}: W = {a:+.4f} + {b:.5f} x points; residual rms '
              f'{np.sqrt(w @ resid ** 2):.5f} against a spread of {spread:.5f} '
              f'(R^2 {1 - (w @ resid ** 2) / spread ** 2:.4f}); max |residual| '
              f'{np.abs(resid).max():.4f}', flush=True)
    print(f'\ndone in {(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
